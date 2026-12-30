"""One training job that also evaluates its own checkpoints: the trainer plus one watcher per agent, side by side.

    python scripts/train_with_watchers.py --config <experiment.yaml> [--headless] [a.b.c=value ...]

Set as an experiment's ``hpc.train_script``, so ``launch_train`` submits it exactly as it would ``scripts/train.py``,
with the same arguments. It starts ``scripts/train.py`` with those arguments, pinned to the first
``in_job_watch.trainer_cpus`` of the job's CPUs, and, once each agent's directory and the run's resolved config exist,
``scripts/watch_residual_eval.py --run <agent dir> --eval_config <in_job_watch.eval_config>`` in follow mode for every
agent (``{trainer.output_dir}/{wandb.project}/{wandb.group}/{group}_a<i>``), each pinned to its own
``in_job_watch.cpus_per_watcher`` CPUs with that many env workers (``task.cfg.num_workers``), ``num_envs`` envs and
``num_rollouts`` episodes per checkpoint. The job's CPUs are ordered so a node's hardware threads of one core stay
together: every block is whole cores. The job needs ``trainer_cpus + agents x cpus_per_watcher`` CPUs (``hpc.cpus``).

Each watcher evaluates the base once, then every checkpoint as it settles, into ``<agent>/<out_name>/results.jsonl``
and its wandb eval run, and exits after the run's last checkpoint. One that fails while training runs is started again
(it resumes from its results), at most ``MAX_RESTARTS`` times. When the trainer exits 0, the watchers get
``in_job_watch.drain_minutes`` to finish what is pending; a watcher with nothing pending is stopped. When the trainer
fails, the watchers are stopped and its exit code is the job's. SIGTERM / SIGINT (SLURM's warning before the walltime)
go to the trainer, which saves its resume slot, and stop the watchers; a relaunch resumes both. Each watcher's output is
``<agent>/<out_name>/watcher.log``.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

TRAIN_SCRIPT = "scripts/train.py"
WATCH_SCRIPT = "scripts/watch_residual_eval.py"
#: restarts of one failed watcher while training runs
MAX_RESTARTS = 3
POLL_SECONDS = 15.0


def core_ordered(cpus: Sequence[int], siblings_of=None) -> List[int]:
    """``cpus`` ordered so each physical core's hardware threads are adjacent (a contiguous block is whole cores)."""
    def read_siblings(cpu: int) -> List[int]:
        text = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text().strip()
        out: List[int] = []
        for part in text.split(","):
            lo, _, hi = part.partition("-")
            out += list(range(int(lo), int(hi or lo) + 1))
        return out

    siblings_of = siblings_of or read_siblings
    mine, ordered = set(cpus), []
    for cpu in sorted(mine):
        if cpu in ordered:
            continue
        ordered += [c for c in siblings_of(cpu) if c in mine and c not in ordered]
    return ordered


def read_settings(config: str, overrides: Sequence[str]):
    """``(in_job_watch, run dir, agent names)`` from the experiment's chain and the CLI, without building the config."""
    from omegaconf import OmegaConf
    from robonuke_rl_core.configfile import cli_layer, load_file_chain

    from my_project.cfg import InJobWatchCfg

    layers = [layer for _, layer in load_file_chain(Path(config))] + [cli_layer(overrides)]

    def select(path: str, default=None):
        value = default
        for layer in layers:
            found = OmegaConf.select(layer, path)
            if found is not None:
                value = found
        return value

    node = OmegaConf.structured(InJobWatchCfg)
    OmegaConf.set_struct(node, True)
    for layer in layers:
        section = OmegaConf.select(layer, "in_job_watch")
        if section is not None:
            node = OmegaConf.merge(node, section)
    watch: InJobWatchCfg = OmegaConf.to_object(node)
    watch.validate(None)
    if not watch.eval_config or not Path(watch.eval_config).is_file():
        raise FileNotFoundError(f"in_job_watch.eval_config {watch.eval_config!r} is not a file")
    from robonuke_rl_core.learners.cfg import TrainerCfg

    output_dir = str(select("trainer.output_dir", TrainerCfg().output_dir))
    project, group = select("wandb.project"), select("wandb.group")
    if not project or not group:
        raise ValueError(f"{config}: wandb.project and wandb.group must be set (launch_train sets both)")
    agents = int(select("experiment.num_agents", 1) or 1)
    run_dir = Path(output_dir) / str(project) / str(group)
    return watch, run_dir, [f"{group}_a{i}" for i in range(agents)]


def pinned(cpus: Sequence[int]):
    cpus = set(cpus)
    return lambda: os.sched_setaffinity(0, cpus)


class Watcher:
    def __init__(self, agent: Path, argv: List[str], cpus: List[int], log: Path) -> None:
        self.agent, self.argv, self.cpus, self.log = agent, argv, cpus, log
        self.proc: Optional[subprocess.Popen] = None
        self.restarts = 0

    def start(self) -> None:
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log, "a") as log:
            self.proc = subprocess.Popen(self.argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                         preexec_fn=pinned(self.cpus))
        print(f"[in_job_watch] {time.strftime('%H:%M:%S')} watcher {self.agent.name} pid {self.proc.pid} on CPUs "
              f"{self.cpus}, log {self.log}", flush=True)

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> None:
        if self.running():
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)


def pending(agent: Path, out_name: str) -> List[int]:
    """The agent's settled checkpoints not yet in its results."""
    import json

    from my_project.residual_eval import pending_steps

    results = agent / out_name / "results.jsonl"
    done = {json.loads(line)["step"] for line in results.read_text().splitlines() if line} if results.exists() else set()
    return pending_steps([agent / "checkpoints"], [done])


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--config" not in argv:
        raise ValueError("train_with_watchers: --config <experiment.yaml> is required (the same arguments as train.py)")
    config = argv[argv.index("--config") + 1]
    overrides = [a for a in argv if "=" in a and not a.startswith("-")]
    watch, run_dir, agent_names = read_settings(config, overrides)
    out_name = watch.out_name or "eval_watch"

    cpus = core_ordered(sorted(os.sched_getaffinity(0)))
    need = watch.trainer_cpus + len(agent_names) * watch.cpus_per_watcher
    if len(cpus) < need:
        raise ValueError(f"train_with_watchers: the job has {len(cpus)} CPUs; the trainer ({watch.trainer_cpus}) and "
                         f"{len(agent_names)} watchers x {watch.cpus_per_watcher} need {need} (hpc.cpus)")
    print(f"[in_job_watch] run {run_dir}, agents {agent_names}; job CPUs {cpus}", flush=True)

    trainer = subprocess.Popen([sys.executable, TRAIN_SCRIPT] + argv, start_new_session=True,
                               preexec_fn=pinned(cpus[:watch.trainer_cpus]))
    print(f"[in_job_watch] trainer pid {trainer.pid} on CPUs {cpus[:watch.trainer_cpus]}", flush=True)

    watchers: Dict[str, Watcher] = {}
    for i, name in enumerate(agent_names):
        start = watch.trainer_cpus + i * watch.cpus_per_watcher
        agent = run_dir / name
        cmd = [sys.executable, WATCH_SCRIPT, "--run", str(agent), "--eval_config", watch.eval_config, "--headless"]
        if watch.out_name:
            cmd += ["--out_name", watch.out_name]
        cmd += [f"task.cfg.scene.num_envs={watch.num_envs}", f"eval.num_rollouts={watch.num_rollouts}",
                f"task.cfg.num_workers={watch.cpus_per_watcher}"]
        watchers[name] = Watcher(agent, cmd, cpus[start:start + watch.cpus_per_watcher], agent / out_name / "watcher.log")

    stopping = {"signal": None}

    def on_signal(signum, frame):  # noqa: ARG001
        stopping["signal"] = signum
        try:
            os.killpg(trainer.pid, signum)  # the trainer saves its resume slot
        except ProcessLookupError:
            pass

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    def stop_all() -> None:
        for w in watchers.values():
            w.stop()

    resolved = [run_dir / "resolved_config.yaml"]
    while trainer.poll() is None:
        if stopping["signal"] is not None:
            stop_all()
        else:
            for w in watchers.values():
                if w.proc is None:
                    if (w.agent / "checkpoints").is_dir() and any(p.is_file() for p in resolved + [w.agent / "resolved_config.yaml"]):
                        w.start()
                elif not w.running() and w.proc.returncode != 0 and w.restarts < MAX_RESTARTS:
                    w.restarts += 1
                    print(f"[in_job_watch] watcher {w.agent.name} exited {w.proc.returncode}; restart "
                          f"{w.restarts}/{MAX_RESTARTS}", flush=True)
                    w.start()
        time.sleep(POLL_SECONDS)
    code = trainer.returncode
    print(f"[in_job_watch] {time.strftime('%H:%M:%S')} trainer exited {code}", flush=True)
    if code != 0 or stopping["signal"] is not None:
        stop_all()
        return code if code != 0 else 128 + int(stopping["signal"])

    # let the last checkpoints settle, then give the watchers until nothing is pending
    from my_project.residual_eval import SETTLED_SECONDS

    time.sleep(SETTLED_SECONDS + POLL_SECONDS)
    deadline = time.time() + 60 * watch.drain_minutes
    while any(w.running() for w in watchers.values()):
        for w in watchers.values():
            if w.running() and not pending(w.agent, out_name):
                time.sleep(POLL_SECONDS)  # a result just written: let the watcher exit on its own first
                if w.running():
                    print(f"[in_job_watch] watcher {w.agent.name}: nothing pending; stopping it", flush=True)
                    w.stop()
        if time.time() > deadline or stopping["signal"] is not None:
            print(f"[in_job_watch] stopping the watchers ({'signal' if stopping['signal'] else 'drain_minutes'})",
                  flush=True)
            stop_all()
            break
        time.sleep(POLL_SECONDS)
    failed = [w.agent.name for w in watchers.values() if w.proc is not None and w.proc.returncode not in (0, -15)]
    never = [w.agent.name for w in watchers.values() if w.proc is None]
    if failed or never:
        print(f"[in_job_watch] watchers failed: {failed}; never started: {never}", flush=True)
    print(f"[in_job_watch] {time.strftime('%H:%M:%S')} done", flush=True)
    return 0

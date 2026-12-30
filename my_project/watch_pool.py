"""One job evaluating the checkpoints of many runs as they appear: a pool of short-lived watchers.

    python scripts/watch_pool.py --runs 'runs/<project>/<group glob>' [...] --eval_config <eval config> \
        [--cpus_per_eval K] [--max_parallel P] [--max_steps_per_eval N] [--out_name NAME] [a.b.c=value ...]

Every ``--poll_seconds`` the pool globs ``--runs`` again (a run started after the pool is picked up), finds each
group's agent directories (``<group>/<group>_a<i>`` holding ``checkpoints/``) and, per agent, the numbered checkpoints
that are settled on disk and not yet in ``<agent>/<out_name>/results.jsonl`` (``residual_eval.pending_steps``). An agent
with pending checkpoints gets one watcher process, ``scripts/watch_residual_eval.py --run <agent> --steps <oldest N>
--headless`` with the eval config and the CLI overrides, plus ``task.cfg.num_workers=K``: it runs the base round if the
agent has none yet, evaluates those checkpoints into the agent's results and its wandb eval run (resumed by id), and
exits. By default one watcher at a time with every CPU of the job (``K`` = the job's CPUs, ``P`` = 1): each agent's
checkpoints are evaluated as fast as the job can, then the next agent's. At most one watcher per agent (its steps stay in
order), at most ``P`` at once; each is pinned to its own block of ``K`` of the job's CPUs (``os.sched_setaffinity``,
inherited by its env workers). The agent waiting longest is served first.

A watcher that exits non-zero is logged and its agent retried at the next poll; after ``--max_failures`` in a row the
agent is dropped (loudly) and the rest go on. An agent is done when its group has the training's ``resume/finished``
marker and nothing is pending; the pool exits when every agent it found is done or dropped and nothing runs (or, with
``--once``, when nothing is pending). SIGTERM / SIGINT stop every watcher; a checkpoint mid-evaluation is evaluated
again by the next pool (results are written per checkpoint). Each watcher's output goes to
``<log_dir>/<agent>_<first step>.log``.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

#: the watcher each evaluation runs (a project script, relative to the project root)
WATCH_SCRIPT = "scripts/watch_residual_eval.py"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True,
                        help="run group directories or glob patterns of them (quoted), globbed again every poll")
    parser.add_argument("--eval_config", required=True, help="the eval config every watcher layers on its run's")
    parser.add_argument("--cpus_per_eval", type=int, default=0,
                        help="CPUs pinned to each watcher, also its task.cfg.num_workers (0: every CPU of the job)")
    parser.add_argument("--max_parallel", type=int, default=1,
                        help="watchers at once (0: as many CPU blocks as the job's CPUs hold)")
    parser.add_argument("--max_steps_per_eval", type=int, default=4,
                        help="checkpoints one watcher evaluates before it exits (the oldest pending)")
    parser.add_argument("--out_name", default=None, help="the watchers' --out_name (default: eval_watch)")
    parser.add_argument("--poll_seconds", type=float, default=30.0)
    parser.add_argument("--max_failures", type=int, default=3, help="failed watchers in a row before an agent is dropped")
    parser.add_argument("--log_dir", default=None, help="watcher logs (default: exp_logs/watch_pool/<SLURM job id or pid>)")
    parser.add_argument("--once", action="store_true", help="exit when nothing is pending instead of waiting for more")
    parser.add_argument("--dry_run", action="store_true", help="print what would be launched now, then exit")
    return parser


@dataclass
class Agent:
    path: Path
    group: Path
    failures: int = 0
    dropped: bool = False
    #: when it was last given a watcher (0: never): the longest-waiting agent goes first
    served: float = 0.0
    proc: Optional[subprocess.Popen] = None
    block: Optional[int] = None
    steps: List[int] = field(default_factory=list)
    log: Optional[Path] = None


def find_agents(patterns: Sequence[str]) -> Dict[Path, Path]:
    """``{agent dir: group dir}`` for every group the patterns match: ``<group>/<group>_a<i>`` with ``checkpoints/``."""
    found: Dict[Path, Path] = {}
    for pattern in patterns:
        for group in sorted(glob.glob(os.path.expanduser(pattern))):
            group = Path(group)
            if not group.is_dir():
                continue
            for agent in sorted(group.iterdir()):
                if re.fullmatch(re.escape(group.name) + r"_a\d+", agent.name) and (agent / "checkpoints").is_dir():
                    found[agent] = group
    return found


def done_steps(agent: Path, out_name: str) -> set:
    """The steps in the agent's results (what its watcher resumes from)."""
    import json

    path = agent / out_name / "results.jsonl"
    if not path.exists():
        return set()
    return {json.loads(line)["step"] for line in path.read_text().splitlines() if line}


def cpu_blocks(cpus: Sequence[int], per_eval: int) -> List[List[int]]:
    """The job's CPUs cut into blocks of ``per_eval`` (a remainder smaller than a block is left out)."""
    cpus = sorted(cpus)
    if per_eval < 1:
        raise ValueError(f"--cpus_per_eval must be >= 1, got {per_eval}")
    if len(cpus) < per_eval:
        raise ValueError(f"--cpus_per_eval {per_eval}: the job has only {len(cpus)} CPUs ({cpus})")
    return [cpus[i:i + per_eval] for i in range(0, len(cpus) - per_eval + 1, per_eval)]


def watcher_argv(agent: Path, steps: Sequence[int], args: argparse.Namespace, overrides: Sequence[str]) -> List[str]:
    argv = [sys.executable, WATCH_SCRIPT, "--run", str(agent), "--eval_config", args.eval_config, "--headless",
            "--steps", *[str(s) for s in steps]]
    if args.out_name:
        argv += ["--out_name", args.out_name]
    return argv + list(overrides) + [f"task.cfg.num_workers={args.cpus_per_eval}"]


def main(argv: Optional[Sequence[str]] = None) -> int:
    from my_project.residual_eval import pending_steps

    args, overrides = build_parser().parse_known_args(argv)
    if any(o.split("=", 1)[0] == "task.cfg.num_workers" for o in overrides):
        raise ValueError("task.cfg.num_workers is the pool's --cpus_per_eval; do not pass it as an override")
    if not Path(args.eval_config).is_file():
        raise FileNotFoundError(f"--eval_config {args.eval_config} is not a file")
    out_name = args.out_name or "eval_watch"
    job_cpus = sorted(os.sched_getaffinity(0))
    if not args.cpus_per_eval:
        args.cpus_per_eval = len(job_cpus)
    blocks = cpu_blocks(job_cpus, args.cpus_per_eval)
    if args.max_parallel:
        if args.max_parallel > len(blocks):
            raise ValueError(f"--max_parallel {args.max_parallel}: the job's CPUs hold only {len(blocks)} blocks of "
                             f"{args.cpus_per_eval}")
        blocks = blocks[: args.max_parallel]
    free = list(range(len(blocks)))
    log_dir = Path(args.log_dir or f"exp_logs/watch_pool/{os.environ.get('SLURM_JOB_ID', os.getpid())}")
    agents: Dict[Path, Agent] = {}
    print(f"[pool] {len(blocks)} watcher slot(s) of {args.cpus_per_eval} CPUs ({blocks}); runs {list(args.runs)}; "
          f"eval {args.eval_config} {list(overrides)}; logs {log_dir}", flush=True)

    stopping = {"signal": None}

    def stop(signum, frame):  # noqa: ARG001
        stopping["signal"] = signal.Signals(signum).name

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def reap() -> None:
        for agent in agents.values():
            if agent.proc is None or agent.proc.poll() is None:
                continue
            code = agent.proc.returncode
            if code == 0:
                agent.failures = 0
                print(f"[pool] {agent.path.name} steps {agent.steps}: done", flush=True)
            else:
                agent.failures += 1
                print(f"[pool] FAILED {agent.path.name} steps {agent.steps}: exit {code} "
                      f"({agent.failures}/{args.max_failures}), log {agent.log}", flush=True)
                if agent.failures >= args.max_failures:
                    agent.dropped = True
                    print(f"[pool] DROPPED {agent.path.name}: {agent.failures} failures in a row", flush=True)
            free.append(agent.block)
            agent.proc, agent.block = None, None

    def kill_all() -> None:
        running = [a for a in agents.values() if a.proc is not None]
        for agent in running:
            try:
                os.killpg(agent.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = time.time() + 30
        for agent in running:
            try:
                agent.proc.wait(timeout=max(0.0, deadline - time.time()))
            except subprocess.TimeoutExpired:
                os.killpg(agent.proc.pid, signal.SIGKILL)

    while True:
        reap()
        if stopping["signal"]:
            print(f"[pool] {stopping['signal']}: stopping {sum(a.proc is not None for a in agents.values())} "
                  "watcher(s)", flush=True)
            kill_all()
            return 0
        for path, group in find_agents(args.runs).items():
            if path not in agents:
                agents[path] = Agent(path=path, group=group)
                print(f"[pool] found {path}", flush=True)
        pending: Dict[Path, List[int]] = {}
        for agent in agents.values():
            if agent.dropped or agent.proc is not None:
                continue
            steps = pending_steps([agent.path / "checkpoints"], [done_steps(agent.path, out_name)])
            if steps:
                pending[agent.path] = steps
        if args.dry_run:
            for path, steps in pending.items():
                print(" ".join(watcher_argv(path, steps[: args.max_steps_per_eval], args, overrides)), flush=True)
            return 0
        for path in sorted(pending, key=lambda p: agents[p].served):
            if not free:
                break
            agent = agents[path]
            agent.steps = pending[path][: args.max_steps_per_eval]
            agent.block = free.pop(0)
            log_dir.mkdir(parents=True, exist_ok=True)
            agent.log = log_dir / f"{path.name}_{agent.steps[0]}.log"
            cpus = set(blocks[agent.block])
            with open(agent.log, "w") as log:
                agent.proc = subprocess.Popen(
                    watcher_argv(path, agent.steps, args, overrides), stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True, preexec_fn=lambda cpus=cpus: os.sched_setaffinity(0, cpus))
            agent.served = time.time()
            print(f"[pool] {path.name} steps {agent.steps} on CPUs {sorted(cpus)} (pid {agent.proc.pid})", flush=True)
        running = any(a.proc is not None for a in agents.values())
        if not running and not pending:
            if args.once:
                print("[pool] --once: nothing pending", flush=True)
                return 0
            live = [a for a in agents.values() if not a.dropped and not (a.group / "resume" / "finished").exists()]
            if agents and not live:
                dropped = [a.path.name for a in agents.values() if a.dropped]
                print(f"[pool] every run finished and evaluated{f'; dropped {dropped}' if dropped else ''}", flush=True)
                return 1 if dropped else 0
        time.sleep(args.poll_seconds)

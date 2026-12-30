"""``my_project/train_with_watchers.py``: the trainer and one watcher per agent in one job, each on its own CPUs; the
watchers finish what is pending after a clean exit and stop with a failed one. Stand-in scripts play the trainer
(writes the run dir and checkpoints) and the watcher (records each checkpoint, exits after the last)."""

import json
import os
from pathlib import Path

import pytest

import my_project.residual_eval as residual_eval
import my_project.train_with_watchers as tww

FAKE_TRAIN = r'''
import json, os, sys, time
from pathlib import Path
args = sys.argv[1:]
over = dict(a.split("=", 1) for a in args if "=" in a)
run = Path(over["trainer.output_dir"]) / over["wandb.project"] / over["wandb.group"]
run.mkdir(parents=True, exist_ok=True)
(run / "resolved_config.yaml").write_text("x: 1\n")
agents = [run / f"{over['wandb.group']}_a{i}" for i in range(int(over["experiment.num_agents"]))]
for a in agents:
    (a / "checkpoints").mkdir(parents=True, exist_ok=True)
(run / "train_cpus.json").write_text(json.dumps(sorted(os.sched_getaffinity(0))))
for step in (99, 199, 299):
    time.sleep(0.3)
    for a in agents:
        (a / "checkpoints" / f"ckpt_{step}.ckpt").touch()
sys.exit(int(over.get("fake.exit", "0")))
'''

FAKE_WATCH = r'''
import json, os, sys, time
from pathlib import Path
args = sys.argv[1:]
agent = Path(args[args.index("--run") + 1])
out = agent / "eval_watch"
out.mkdir(parents=True, exist_ok=True)
(out / "cpus.json").write_text(json.dumps({"cpus": sorted(os.sched_getaffinity(0)), "argv": args}))
done = set()
while True:
    for p in sorted((agent / "checkpoints").glob("ckpt_*.ckpt")):
        step = int(p.stem.split("_")[1])
        if step not in done:
            done.add(step)
            with open(out / "results.jsonl", "a") as f:
                f.write(json.dumps({"step": step}) + "\n")
            if step >= 299:
                sys.exit(0)
    time.sleep(0.1)
'''


@pytest.fixture
def job(tmp_path, monkeypatch):
    train, watch = tmp_path / "train.py", tmp_path / "watch.py"
    train.write_text(FAKE_TRAIN)
    watch.write_text(FAKE_WATCH)
    monkeypatch.setattr(tww, "TRAIN_SCRIPT", str(train))
    monkeypatch.setattr(tww, "WATCH_SCRIPT", str(watch))
    monkeypatch.setattr(tww, "POLL_SECONDS", 0.1)
    monkeypatch.setattr(residual_eval, "SETTLED_SECONDS", 0.0)
    eval_config = tmp_path / "eval.yaml"
    eval_config.write_text("eval:\n  num_rollouts: 4\n")
    config = tmp_path / "exp.yaml"
    config.write_text(f"in_job_watch:\n  eval_config: {eval_config}\n  trainer_cpus: 1\n  cpus_per_watcher: 1\n"
                      "  num_envs: 4\n  num_rollouts: 4\n")
    args = ["--config", str(config), "--headless", f"trainer.output_dir={tmp_path / 'runs'}", "wandb.project=p",
            "wandb.group=g", "experiment.num_agents=2"]
    return tmp_path / "runs" / "p" / "g", args


def _results(agent: Path):
    path = agent / "eval_watch" / "results.jsonl"
    return [json.loads(line)["step"] for line in path.read_text().splitlines()] if path.exists() else []


def test_every_agent_gets_its_own_pinned_watcher_and_every_checkpoint_is_evaluated(job):
    run, args = job
    assert tww.main(args) == 0
    order = tww.core_ordered(sorted(os.sched_getaffinity(0)))
    train_cpus = json.loads((run / "train_cpus.json").read_text())
    assert train_cpus == sorted(order[:1])
    seen = set(train_cpus)
    for i in range(2):
        agent = run / f"g_a{i}"
        assert _results(agent) == [99, 199, 299]
        info = json.loads((agent / "eval_watch" / "cpus.json").read_text())
        assert len(info["cpus"]) == 1 and not seen & set(info["cpus"])
        seen |= set(info["cpus"])
        assert info["argv"][-3:] == ["task.cfg.scene.num_envs=4", "eval.num_rollouts=4", "task.cfg.num_workers=1"]
        assert "--headless" in info["argv"] and "--once" not in info["argv"]


def test_a_failed_trainer_stops_the_watchers_and_its_exit_code_is_the_jobs(job):
    run, args = job
    assert tww.main(args + ["fake.exit=3"]) == 3


def test_too_few_cpus_for_the_trainer_and_its_watchers_is_refused(job, monkeypatch):
    run, args = job
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1})
    with pytest.raises(ValueError, match="need 3"):
        tww.main(args)


def test_core_ordered_keeps_a_cores_threads_together():
    siblings = lambda c: [c % 48, c % 48 + 48]
    assert tww.core_ordered([28, 29, 76, 77, 30, 78], siblings) == [28, 76, 29, 77, 30, 78]


def test_the_section_refuses_envs_that_do_not_split_evenly_over_the_workers():
    from my_project.cfg import InJobWatchCfg

    with pytest.raises(ValueError, match="divide"):
        InJobWatchCfg(eval_config="x", cpus_per_watcher=3, num_envs=100).validate(None)

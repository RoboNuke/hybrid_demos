"""``my_project/watch_pool.py``: the pool finds agents, hands each its oldest pending checkpoints, one watcher per agent,
pinned to its own CPU block, and exits when every finished run is evaluated. The watcher is a stand-in script that
records the steps it was given (the real one needs the sim)."""

import json
import os
import sys
import time
from pathlib import Path

import pytest

import my_project.residual_eval as residual_eval
import my_project.watch_pool as pool

FAKE_WATCHER = r'''
import json, os, sys, time
from pathlib import Path
args = sys.argv[1:]
run = Path(args[args.index("--run") + 1])
steps = []
for a in args[args.index("--steps") + 1:]:
    if not a.isdigit():
        break
    steps.append(int(a))
out = run / "eval_watch"
out.mkdir(exist_ok=True)
with open(out / "results.jsonl", "a") as f:
    if not (out / "base").exists():
        (out / "base").touch()
        f.write(json.dumps({"step": 0}) + "\n")
    for s in steps:
        f.write(json.dumps({"step": s}) + "\n")
with open(run.parent / "calls.jsonl", "a") as f:
    f.write(json.dumps({"agent": run.name, "steps": steps, "cpus": sorted(os.sched_getaffinity(0)),
                        "argv": args}) + "\n")
time.sleep(0.2)
'''


def _run_dir(root: Path, group: str, agents: int, steps, finished=True) -> Path:
    g = root / group
    for i in range(agents):
        ckpt = g / f"{group}_a{i}" / "checkpoints"
        ckpt.mkdir(parents=True)
        for s in steps:
            (ckpt / f"ckpt_{s}.ckpt").touch()
        (ckpt / "ckpt_best.ckpt").touch()
    if finished:
        (g / "resume").mkdir()
        (g / "resume" / "finished").touch()
    return g


@pytest.fixture
def setup(tmp_path, monkeypatch):
    script = tmp_path / "fake_watch.py"
    script.write_text(FAKE_WATCHER)
    monkeypatch.setattr(pool, "WATCH_SCRIPT", str(script))
    monkeypatch.setattr(residual_eval, "SETTLED_SECONDS", 0.0)
    eval_config = tmp_path / "eval.yaml"
    eval_config.write_text("eval:\n  num_rollouts: 4\n")
    return tmp_path, eval_config


def _calls(group: Path):
    path = group / "calls.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_cpu_blocks_cut_the_jobs_cpus_and_refuse_a_block_larger_than_the_job():
    assert pool.cpu_blocks([5, 1, 2, 3, 4, 0, 6], 3) == [[0, 1, 2], [3, 4, 5]]
    with pytest.raises(ValueError, match="only 2 CPUs"):
        pool.cpu_blocks([0, 1], 4)


def test_find_agents_takes_only_the_groups_own_agent_dirs_with_checkpoints(tmp_path):
    g = _run_dir(tmp_path, "grp_x", 2, [99])
    (g / "grp_x_a9").mkdir()  # no checkpoints/
    (g / "other_a0" / "checkpoints").mkdir(parents=True)
    assert sorted(p.name for p in pool.find_agents([str(tmp_path / "grp_*")])) == ["grp_x_a0", "grp_x_a1"]


def test_every_pending_checkpoint_is_evaluated_in_order_one_watcher_per_agent_then_the_pool_exits(setup):
    root, eval_config = setup
    g1 = _run_dir(root, "runA", 3, [99, 199, 299, 399, 499])
    g2 = _run_dir(root, "runB", 1, [99, 199])
    cpus = sorted(os.sched_getaffinity(0))
    per = 1
    code = pool.main(["--runs", str(root / "run*"), "--eval_config", str(eval_config), "--cpus_per_eval", str(per),
                      "--max_steps_per_eval", "2", "--poll_seconds", "0.1", "--log_dir", str(root / "logs"),
                      "task.cfg.scene.num_envs=25"])
    assert code == 0
    for group, agents, steps in ((g1, 3, [99, 199, 299, 399, 499]), (g2, 1, [99, 199])):
        for i in range(agents):
            agent = group / f"{group.name}_a{i}"
            assert [r["step"] for r in map(json.loads, (agent / "eval_watch" / "results.jsonl").read_text().splitlines())] \
                == [0] + steps
    calls = _calls(g1)
    assert [c["steps"] for c in calls if c["agent"] == "runA_a0"] == [[99, 199], [299, 399], [499]]
    for c in calls + _calls(g2):
        assert len(c["cpus"]) == per and c["cpus"][0] in cpus
        assert c["argv"][-2:] == ["task.cfg.scene.num_envs=25", "task.cfg.num_workers=1"]
        assert "--headless" in c["argv"]


def test_an_unfinished_run_keeps_the_pool_waiting_and_once_does_not(setup):
    root, eval_config = setup
    _run_dir(root, "runC", 1, [99], finished=False)
    code = pool.main(["--runs", str(root / "runC"), "--eval_config", str(eval_config), "--cpus_per_eval", "1",
                      "--poll_seconds", "0.1", "--log_dir", str(root / "logs"), "--once"])
    assert code == 0
    assert [c["steps"] for c in _calls(root / "runC")] == [[99]]


def test_a_failing_watcher_is_retried_then_its_agent_dropped_and_the_pool_says_so(setup, monkeypatch):
    root, eval_config = setup
    bad = root / "bad.py"
    bad.write_text("import sys; sys.exit(3)\n")
    monkeypatch.setattr(pool, "WATCH_SCRIPT", str(bad))
    _run_dir(root, "runD", 1, [99])
    code = pool.main(["--runs", str(root / "runD"), "--eval_config", str(eval_config), "--cpus_per_eval", "1",
                      "--poll_seconds", "0.05", "--max_failures", "2", "--log_dir", str(root / "logs")])
    assert code == 1
    assert len(list((root / "logs").glob("*.log"))) >= 1


def test_num_workers_is_the_pools_to_set(setup):
    root, eval_config = setup
    with pytest.raises(ValueError, match="cpus_per_eval"):
        pool.main(["--runs", str(root), "--eval_config", str(eval_config), "task.cfg.num_workers=2"])

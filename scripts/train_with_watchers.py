"""A training job that evaluates its own checkpoints: ``scripts/train.py`` plus one watcher per agent, each pinned to
its own CPUs. Set as an experiment's ``hpc.train_script``; delegates to :func:`my_project.train_with_watchers.main`
(its docstring has the details, the ``in_job_watch`` section its settings). Runs from the project root and starts no
simulator itself."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make my_project importable

if __name__ == "__main__":
    from my_project.train_with_watchers import main

    raise SystemExit(main())

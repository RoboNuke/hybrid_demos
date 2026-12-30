"""One job evaluating many runs' checkpoints as they appear, a short-lived watcher per agent and batch of checkpoints:
delegates to :func:`my_project.watch_pool.main` (its docstring has the flags). Runs from the project root. Starts no
simulator itself: each watcher is its own ``scripts/watch_residual_eval.py`` process."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make my_project importable

if __name__ == "__main__":
    from my_project.watch_pool import main

    raise SystemExit(main())

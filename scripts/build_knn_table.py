"""The residual_noise.knn_table lookup table (my_project/wrappers/residual_policy/knn_table.py): the demos' residual std
over state features, from a residual launch config's raw demo file, its base's BC split and its knn_table settings.

    python scripts/build_knn_table.py --config configs/experiments/explore_final/square/square_exp-fn_b1.yaml
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make my_project importable

if __name__ == "__main__":
    from my_project.wrappers.residual_policy.knn_table import main

    raise SystemExit(main())

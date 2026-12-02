"""A copy of a LeRobot demo dataset with every frame whose action is in a band masked out of BC's loss
(my_project/demos/action_filter.py); no sim.

    python scripts/filter_demos.py --dataset data/robomimic_square_mh_300 --out data/robomimic_square_mh_300_abs_offset \
        --dim 0 --scale 50 --low 7 --high 14
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make my_project importable

if __name__ == "__main__":
    from my_project.demos.action_filter import main

    raise SystemExit(main())

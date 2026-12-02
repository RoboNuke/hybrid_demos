"""A copy of a LeRobot demo dataset whose frames with an action in a band are masked out of BC's loss
(``scripts/filter_demos.py``).

A frame is masked when ``low < v < high``, ``v`` its action column ``dim`` in plot units (times ``scale``; Square's x:
50 mm per action unit), or ``|v|`` with ``magnitude``. Every frame and episode is kept as it is; each parquet file gains
the column ``mask_key`` (float32: 1 trained on, 0 masked), which ``bc.loss_mask_key`` names for the BC loss: a masked
frame's action adds nothing to the loss of any window whose label holds it, and its observation is still a window's
input. ``meta/info.json`` records the filter and the column (``loss_mask_key``; the analysis notebook drops the masked
frames by it).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

__all__ = ["filter_dataset", "main"]


def filter_dataset(dataset: str, out: str, *, dim: int, scale: float, low: float, high: float, magnitude: bool,
                   action_key: str = "action", mask_key: str = "loss_mask") -> Dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    src, dst = Path(dataset).expanduser().resolve(), Path(out).expanduser().resolve()
    if not low < high:
        raise ValueError(f"the band needs low < high, got ({low}, {high})")
    if dst.exists():
        raise FileExistsError(f"{dst} exists; remove it first")
    info = json.loads((src / "meta" / "info.json").read_text())
    with open(src / "meta" / "episodes.jsonl") as f:
        listed = [json.loads(line) for line in f]

    frames = masked = 0
    for entry in listed:
        table = pq.read_table(src / entry["file"])
        if mask_key in table.schema.names:
            raise ValueError(f"{src / entry['file']} already has a {mask_key!r} column")
        column = table.column(action_key).combine_chunks()
        actions = column.flatten().to_numpy(zero_copy_only=False).reshape(len(table), column.type.list_size)
        v = actions[:, dim] * scale
        v = np.abs(v) if magnitude else v
        mask = ~((v > low) & (v < high))
        frames += len(table)
        masked += int((~mask).sum())
        (dst / entry["file"]).parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table.append_column(mask_key, pa.array(mask.astype(np.float32))), dst / entry["file"])

    band = f"{low} < {'|v|' if magnitude else 'v'} < {high}"
    summary = {"source": str(src), "dim": dim, "scale": scale, "low": low, "high": high, "magnitude": magnitude,
               "band_masked": band, "action_key": action_key, "frames": frames, "masked": masked,
               "frames_trained": frames - masked}
    (dst / "meta").mkdir()
    shutil.copy(src / "meta" / "episodes.jsonl", dst / "meta" / "episodes.jsonl")
    info.update({"loss_mask_key": mask_key, "filter": summary})
    info.setdefault("features", {})[mask_key] = 1
    (dst / "meta" / "info.json").write_text(json.dumps(info, indent=2))
    for folder in ("meta/sessions", "states"):
        if (src / folder).is_dir():
            shutil.copytree(src / folder, dst / folder)
    return summary


def main(argv: Optional[list] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dataset", required=True, help="the source LeRobot dataset folder")
    p.add_argument("--out", required=True, help="the new dataset folder (must not exist)")
    p.add_argument("--dim", type=int, required=True, help="the action column filtered on")
    p.add_argument("--scale", type=float, default=1.0, help="plot units per action unit (Square's x: 50, mm)")
    p.add_argument("--low", type=float, required=True, help="frames with low < v < high are masked (plot units)")
    p.add_argument("--high", type=float, required=True)
    p.add_argument("--magnitude", action="store_true", help="filter on |v| instead of v")
    p.add_argument("--action_key", default="action")
    p.add_argument("--mask_key", default="loss_mask", help="the mask column written (bc.loss_mask_key)")
    args = p.parse_args(argv)
    summary = filter_dataset(args.dataset, args.out, dim=args.dim, scale=args.scale, low=args.low, high=args.high,
                             magnitude=args.magnitude, action_key=args.action_key, mask_key=args.mask_key)
    print(json.dumps(summary, indent=2))
    return 0

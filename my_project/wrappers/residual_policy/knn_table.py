"""``residual_noise.knn_table``: the exploration noise's std per action dim from a lookup table of the demos' residual
std over a few state features (``scripts/build_knn_table.py`` builds it offline; :class:`KnnTableSource` reads it
every acting step).

**Features** (``residual_noise.knn_table.points`` / ``features``, config only): named 3D points read from the agent's
observation -- ``{pos: [start, stop]}`` columns, ``{const: [x, y, z]}`` a fixed world position, ``{pos, offset}`` columns
plus a fixed offset, ``{pos, offset, quat, quat_order}`` the offset in the frame of that orientation (``wxyz`` or
``xyzw``) -- and features over them: ``distance`` ``{a, b}`` ``|a - b|``, ``min_distance`` ``{a: [...], b}`` the closest
of several points to ``b``, ``obs`` ``{column}`` one observation column. :func:`compute_features` is the one definition,
in torch, used by the builder on the demo frames and by the source on the live observations.

**The table** (:func:`build_table`): the base's raw demo file (every episode of its dataset, the base's own sampled
actions), its BC split's ``split`` part (``test``: the episodes it never trained on), frame 0 left out with
``drop_first_frame``; the residual ``executed - base`` on the residual's action dims (the dims ``drop_columns.action``
leaves). Each feature is divided by its std over those frames (``scale_features``); a regular grid of ``grid[j]``
points per feature spans each feature's ``range_quantile`` range; at every grid point, per action dim, the std of the
residuals of the ``k`` nearest frames. Raw action units: the additive residual's ``s`` (sent units).

**Online** (:class:`KnnTableSource`): the features of each row's observation, their fractional grid position (clamped
to the grid: a state past the demos' range takes the edge's value), and the table interpolated multilinearly
(bilinear for two features, trilinear for three) -- device ops only, fixed shapes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch

__all__ = ["TABLE_FORMAT", "FeatureSpec", "compute_features", "check_feature_spec", "build_table", "save_table", "load_table",
           "KnnTableSource", "main"]

#: the table file's format tag
TABLE_FORMAT = "residual_noise_knn_table/v1"
FEATURE_TYPES = ("distance", "min_distance", "obs")


def _plain(value: Any) -> Any:
    """An OmegaConf node (or anything) as plain Python containers."""
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(value):
            return OmegaConf.to_container(value, resolve=True)
    except ImportError:  # pragma: no cover
        pass
    return value


def point_dict(points: Any) -> Dict[str, Any]:
    """``residual_noise.knn_table.points`` as ``{name: spec}``. The config writes them as a list of ``{name, ...spec}``
    (the training config is merged in struct mode, which refuses new keys in a dict field; a list is replaced whole);
    a table file stores the dict, which is also accepted as it is."""
    points = _plain(points)
    if not points:
        return {}
    if isinstance(points, dict):
        return dict(points)
    if not isinstance(points, (list, tuple)):
        raise ValueError(f"residual_noise.knn_table.points: a list of {{name, ...}}, got {type(points).__name__}")
    out = {}
    for i, entry in enumerate(points):
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            raise ValueError(f"residual_noise.knn_table.points[{i}]: a mapping with a name, got {entry!r}")
        name = entry["name"]
        if name in out:
            raise ValueError(f"residual_noise.knn_table.points: {name!r} appears twice")
        out[name] = {k: v for k, v in entry.items() if k != "name"}
    return out


def check_feature_spec(points: Any, features: Sequence[Any], obs_width: int | None = None) -> None:
    """The feature definitions are well formed (and, with ``obs_width``, read only observation columns)."""
    points, features = point_dict(points), _plain(features) or []
    if not features:
        raise ValueError("residual_noise.knn_table.features: at least one feature")

    def cols(where: str, span: Any, width: int | None = None) -> None:
        if not (isinstance(span, (list, tuple)) and len(span) == 2 and all(isinstance(v, int) for v in span)
                and 0 <= span[0] < span[1]):
            raise ValueError(f"{where}: [start, stop) observation columns, got {span!r}")
        if width is not None and span[1] - span[0] != width:
            raise ValueError(f"{where}: {width} columns, got {span!r}")
        if obs_width is not None and span[1] > obs_width:
            raise ValueError(f"{where}: columns {span} run past the {obs_width}-wide observation")

    for name, spec in points.items():
        where = f"residual_noise.knn_table.points.{name}"
        if not isinstance(spec, dict) or ("pos" in spec) == ("const" in spec):
            raise ValueError(f"{where}: exactly one of pos / const, got {spec!r}")
        if "const" in spec:
            if len(spec["const"]) != 3 or set(spec) != {"const"}:
                raise ValueError(f"{where}: const [x, y, z] and nothing else, got {spec!r}")
            continue
        cols(f"{where}.pos", spec["pos"], 3)
        if "offset" in spec and len(spec["offset"]) != 3:
            raise ValueError(f"{where}.offset: [x, y, z], got {spec['offset']!r}")
        if "quat" in spec:
            if "offset" not in spec:
                raise ValueError(f"{where}: quat rotates the offset; set offset")
            cols(f"{where}.quat", spec["quat"], 4)
            if spec.get("quat_order") not in ("wxyz", "xyzw"):
                raise ValueError(f"{where}.quat_order: wxyz or xyzw, got {spec.get('quat_order')!r}")
        unknown = set(spec) - {"pos", "offset", "quat", "quat_order"}
        if unknown:
            raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
    names = []
    for i, feat in enumerate(features):
        where = f"residual_noise.knn_table.features[{i}]"
        if not isinstance(feat, dict) or feat.get("type") not in FEATURE_TYPES or not feat.get("name"):
            raise ValueError(f"{where}: a name and a type in {FEATURE_TYPES}, got {feat!r}")
        names.append(feat["name"])
        if feat["type"] == "obs":
            c = feat.get("column")
            if not isinstance(c, int) or c < 0 or (obs_width is not None and c >= obs_width):
                raise ValueError(f"{where}: column, an observation column, got {c!r}")
            continue
        sources = [feat.get("a")] if feat["type"] == "distance" else list(feat.get("a") or [])
        for p in sources + [feat.get("b")]:
            if p not in points:
                raise ValueError(f"{where}: point {p!r} is not in residual_noise.knn_table.points {sorted(points)}")
        if not sources:
            raise ValueError(f"{where}: min_distance needs a: [point, ...]")
    if len(set(names)) != len(names):
        raise ValueError(f"residual_noise.knn_table.features: names must be unique, got {names}")


def _quat_to_mat(q: torch.Tensor, order: str) -> torch.Tensor:
    w, x, y, z = (q[..., 0], q[..., 1], q[..., 2], q[..., 3]) if order == "wxyz" else (q[..., 3], q[..., 0], q[..., 1], q[..., 2])
    n = torch.sqrt(w * w + x * x + y * y + z * z).clamp_min(1e-12)
    w, x, y, z = w / n, x / n, y / n, z / n
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


class FeatureSpec:
    """The feature definitions with their constants and offsets as tensors on ``device``, made once: :meth:`__call__`
    is device ops only (no upload per call), so the acting step stays on the device."""

    def __init__(self, points: Any, features: Sequence[Any], device: Any = "cpu",
                 dtype: torch.dtype = torch.float32) -> None:
        self.points, self.features = point_dict(points), _plain(features)
        self.const, self.offset = {}, {}
        for name, spec in self.points.items():
            if "const" in spec:
                self.const[name] = torch.tensor(spec["const"], dtype=dtype, device=device)
            elif "offset" in spec:
                self.offset[name] = torch.tensor(spec["offset"], dtype=dtype, device=device)

    def point(self, name: str, obs: torch.Tensor) -> torch.Tensor:
        spec = self.points[name]
        if name in self.const:
            return self.const[name].to(obs.dtype).expand(*obs.shape[:-1], 3)
        p = obs[..., spec["pos"][0]:spec["pos"][1]]
        if name in self.offset:
            offset = self.offset[name].to(obs.dtype)
            if "quat" in spec:
                R = _quat_to_mat(obs[..., spec["quat"][0]:spec["quat"][1]], spec["quat_order"])
                offset = (R @ offset.unsqueeze(-1)).squeeze(-1)
            p = p + offset
        return p

    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        out = []
        for feat in self.features:
            if feat["type"] == "obs":
                out.append(obs[..., feat["column"]])
                continue
            b = self.point(feat["b"], obs)
            sources = [feat["a"]] if feat["type"] == "distance" else list(feat["a"])
            dists = torch.stack([torch.linalg.norm(self.point(a, obs) - b, dim=-1) for a in sources], dim=-1)
            out.append(dists.min(dim=-1).values)
        return torch.stack(out, dim=-1)


def _point(spec: Dict[str, Any], obs: torch.Tensor) -> torch.Tensor:
    """One point spec at ``obs`` (a convenience for checks; the live path uses :class:`FeatureSpec`)."""
    return FeatureSpec({"p": spec}, [], obs.device, obs.dtype).point("p", obs)


def compute_features(obs: torch.Tensor, points: Any, features: Sequence[Any]) -> torch.Tensor:
    """``(..., obs)`` observations -> ``(..., F)`` features, in the order of ``features`` (raw units: m, rad, ...):
    :class:`FeatureSpec`, built for this call (the builder's use; the online source builds its own once)."""
    return FeatureSpec(points, features, obs.device, obs.dtype)(obs)


# -------------------------------------------------------------------------------------------------------- building
def build_table(features: torch.Tensor, residual: torch.Tensor, *, k: int, grid: Sequence[int],
                range_quantile: float = 1.0, scale_features: bool = True) -> Dict[str, torch.Tensor]:
    """The kNN std table from ``(N, F)`` features and ``(N, A)`` residuals: ``{lo, hi, values (A, *grid), scale}``."""
    import numpy as np
    from scipy.spatial import cKDTree

    X = features.double().cpu().numpy()
    Y = residual.double().cpu().numpy()
    n, F = X.shape
    if len(grid) != F or any(int(g) < 2 for g in grid):
        raise ValueError(f"residual_noise.knn_table.grid: {F} numbers >= 2 (one per feature), got {list(grid)}")
    if not 1 <= k <= n:
        raise ValueError(f"residual_noise.knn_table.k {k}: between 1 and the {n} frames")
    q = (1 - range_quantile) / 2
    lo = np.quantile(X, q, axis=0) if q > 0 else X.min(axis=0)
    hi = np.quantile(X, 1 - q, axis=0) if q > 0 else X.max(axis=0)
    flat = hi <= lo
    hi = np.where(flat, lo + 1.0, hi)  # a constant feature: any span, every grid point the same
    scale = X.std(axis=0) if scale_features else np.ones(F)
    scale = np.where(scale > 0, scale, 1.0)
    axes = [np.linspace(lo[j], hi[j], int(grid[j])) for j in range(F)]
    mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, F)
    _, idx = cKDTree(X / scale).query(mesh / scale, k=k)
    idx = idx.reshape(len(mesh), k)
    values = np.stack([Y[idx, d].std(axis=1) for d in range(Y.shape[1])])  # (A, cells)
    return {"lo": torch.tensor(lo, dtype=torch.float32), "hi": torch.tensor(hi, dtype=torch.float32),
            "scale": torch.tensor(scale, dtype=torch.float32),
            "values": torch.tensor(values.reshape(Y.shape[1], *[int(g) for g in grid]), dtype=torch.float32)}


def save_table(path: Any, table: Dict[str, torch.Tensor], *, points: Any, features: Sequence[Any],
               fingerprint: Dict[str, Any], meta: Dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": TABLE_FORMAT, **table, "points": point_dict(points), "features": _plain(features),
                "fingerprint": fingerprint, "meta": meta}, path)


def load_table(path: Any) -> Dict[str, Any]:
    data = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(data, dict) or data.get("format") != TABLE_FORMAT:
        raise ValueError(f"residual_noise.knn_table.path {path} is not a kNN std table ({TABLE_FORMAT}): build one with "
                         "scripts/build_knn_table.py")
    return data


# ---------------------------------------------------------------------------------------------------------- online
class KnnTableSource:
    """``s`` per action dim from the table: the observation's features, their grid position, multilinear
    interpolation. ``units = "correction"``: raw action units, the additive residual's sent units."""

    units = "correction"

    def __init__(self, table: Dict[str, Any], device: Any) -> None:
        self.points, self.features = table["points"], table["features"]
        self.spec = FeatureSpec(self.points, self.features, device)  # constants on the device, made once
        self.values = table["values"].to(device)  # (A, g1, ..., gF)
        self.lo, self.hi = table["lo"].to(device), table["hi"].to(device)
        self.F = self.lo.shape[0]
        self.grid = torch.tensor(self.values.shape[1:], device=device)
        A = self.values.shape[0]
        self.flat = self.values.reshape(A, -1)  # (A, cells)
        # the flat index stride of each feature axis, and the 2^F corners of a cell (0 / 1 per axis)
        sizes = list(self.values.shape[1:])
        strides = [1] * self.F
        for j in range(self.F - 2, -1, -1):
            strides[j] = strides[j + 1] * sizes[j + 1]
        self.strides = torch.tensor(strides, device=device)
        self.corners = torch.tensor([[(c >> (self.F - 1 - j)) & 1 for j in range(self.F)] for c in range(2 ** self.F)],
                                    device=device)  # (2^F, F)

    def s(self, observations: torch.Tensor) -> torch.Tensor:
        x = self.spec(observations)  # (..., F)
        lead = x.shape[:-1]
        x = x.reshape(-1, self.F)
        pos = (x - self.lo) / (self.hi - self.lo) * (self.grid - 1)  # fractional grid index
        pos = torch.minimum(pos.clamp_min(0.0), (self.grid - 1).to(pos.dtype))
        base = torch.minimum(pos.floor().long(), self.grid - 2)  # the cell's lower corner (the last cell for the edge)
        frac = pos - base  # (R, F) in [0, 1]
        idx = base.unsqueeze(1) + self.corners.unsqueeze(0)  # (R, 2^F, F)
        flat_idx = (idx * self.strides).sum(-1)  # (R, 2^F)
        w = torch.where(self.corners.unsqueeze(0).bool(), frac.unsqueeze(1), 1 - frac.unsqueeze(1)).prod(-1)  # (R, 2^F)
        vals = self.flat[:, flat_idx]  # (A, R, 2^F)
        out = (vals * w.unsqueeze(0)).sum(-1).T  # (R, A)
        return out.reshape(*lead, -1)


# ----------------------------------------------------------------------------------------------- the build script
def _load_cfg(path: str):
    """The launch config's sections the builder reads, under their defaults -- plain YAML, no sim."""
    from omegaconf import OmegaConf

    from robonuke_rl_core.config import load_file_chain

    from my_project.cfg import BasePolicyCfg, DropColumnsCfg, KnnTableNoiseCfg

    merged = OmegaConf.merge(*[layer for _, layer in load_file_chain(Path(path))])
    knn = OmegaConf.merge(OmegaConf.structured(KnnTableNoiseCfg), OmegaConf.select(merged, "residual_noise.knn_table",
                                                                                  default={}) or {})
    drop = OmegaConf.merge(OmegaConf.structured(DropColumnsCfg), merged.get("drop_columns", {}) or {})
    base = OmegaConf.merge(OmegaConf.structured(BasePolicyCfg), merged.get("base_policy", {}) or {})
    demo = OmegaConf.select(merged, "ddpg.demo_transitions")
    if not demo:
        raise ValueError(f"{path}: ddpg.demo_transitions (the raw demo file) is not set")
    return knn, drop, base, str(demo)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build a residual_noise.knn_table lookup table from a launch config: its "
                                     "raw demo file (ddpg.demo_transitions), its base's BC split, its knn_table settings.")
    parser.add_argument("--config", required=True, help="the residual launch config (residual_noise.knn_table set)")
    parser.add_argument("--out", default=None, help="the table to write (default: residual_noise.knn_table.path)")
    args = parser.parse_args(argv)
    from omegaconf import OmegaConf

    from robonuke_rl_core.evaluation import resolved_config_path

    from my_project.bc.dataset import split_episode_files

    knn, drop, base, demo_path = _load_cfg(args.config)
    out = args.out or knn.path
    if not out:
        raise ValueError("--out or residual_noise.knn_table.path")
    check_feature_spec(knn.points, knn.features)
    raw = torch.load(demo_path, map_location="cpu", weights_only=False)
    fingerprint = {k: v for k, v in raw["meta"]["fingerprint"].items() if k != "dataset"}
    if not base.base_run:
        raise ValueError("base_policy.base_run: the builder reads the base's BC split from its local run directory")
    resolved = OmegaConf.load(resolved_config_path(Path(base.base_run)))
    bc = resolved.bc
    dataset = Path(str(bc.dataset)).expanduser()
    if Path(raw["meta"]["fingerprint"]["dataset"]).resolve() != dataset.resolve():
        raise ValueError(f"{demo_path} was made from {raw['meta']['fingerprint']['dataset']}, the base trained on {dataset}")
    split = split_episode_files(str(dataset), bc.num_demos, float(bc.test_split), int(resolved.experiment.seed))
    keep = {Path(p).name for p in split[knn.split]}
    first = 1 if knn.drop_first_frame else 0
    episodes = [e for e in raw["episodes"] if e["file"] in keep]
    if not episodes:
        raise ValueError(f"{demo_path}: none of its episodes is in the base's {knn.split!r} split")
    states = torch.cat([e["states"][first:] for e in episodes]).double()
    residual = torch.cat([(e["actions"] - e["base_actions"])[first:] for e in episodes]).double()
    if drop.enabled:  # the agent's observation and action, as the residual sees them
        gone = sorted({c for a, b in drop.observation for c in range(int(a), int(b))})
        states = states[:, [c for c in range(states.shape[1]) if c not in gone]]
        residual = residual[:, [d for d in range(residual.shape[1]) if d not in set(int(a) for a in drop.action)]]
    check_feature_spec(knn.points, knn.features, obs_width=states.shape[1])
    feats = compute_features(states, knn.points, knn.features)
    table = build_table(feats, residual, k=int(knn.k), grid=list(knn.grid), range_quantile=float(knn.range_quantile),
                        scale_features=bool(knn.scale_features))
    meta = {"config": str(args.config), "raw_demos": demo_path, "split": knn.split, "episodes": len(episodes),
            "frames": int(states.shape[0]), "drop_first_frame": bool(knn.drop_first_frame), "k": int(knn.k),
            "grid": list(knn.grid), "range_quantile": float(knn.range_quantile), "scale_features": bool(knn.scale_features)}
    save_table(out, table, points=knn.points, features=knn.features, fingerprint=fingerprint, meta=meta)
    names = [f["name"] for f in _plain(knn.features)]
    print(f"[knn_table] {len(episodes)} {knn.split} episodes, {states.shape[0]} frames, {residual.shape[1]} action dims; "
          f"features {names}, range lo {table['lo'].tolist()} hi {table['hi'].tolist()}; grid {list(knn.grid)}, k {knn.k}")
    v = table["values"].reshape(table["values"].shape[0], -1)
    print(f"[knn_table] std per dim (raw units) min {v.min(1).values.tolist()}\n            max {v.max(1).values.tolist()}")
    print(f"[knn_table] -> {out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

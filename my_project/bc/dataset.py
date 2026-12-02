"""Demonstrations for behaviour cloning: a LeRobot parquet dataset, windowed for diffusion.

**The format the trainer consumes** (any preprocessing must keep it): a LeRobot-style dataset
directory, as ``scripts/record_demos.py`` writes it, whose ``data/**/*.parquet`` rows carry ``episode_index``, ``frame_index``, an observation
column (``bc.obs_key``, a fixed-length float vector) and an action column (``bc.action_key``).
Every column the policy sees is one flat vector per frame; nothing else is read.

Windows follow robust-rearrangement's ``StateDataset`` (predicting future actions only):
a window is ``n_obs_steps + horizon - 1`` frames; the first ``n_obs_steps`` frames are the
observation history and the ``horizon`` actions start at the last observed frame. Episodes
are padded by repeating their first frame (``n_obs_steps - 1`` before) and last frame
(``action_horizon - 1`` after), so every frame gets to be "now".

With ``model.actor.action_frame: ee_at_obs`` a window's ``horizon`` actions are its absolute
targets expressed in the EE frame of its last observed frame (``action_frame.to_ee_frame``): one
label per window, not per frame, so they are built here (:func:`window_actions`).

``bc.num_demos`` training episodes are drawn at random, and the test set is drawn from the
episodes left over (see :func:`split_episodes`). Changed from the reference: the train / test
split is **by episode**. The reference split the windows, so neighbouring windows of one
demonstration landed on both sides and the test loss partly measured memorization.
Normalization stats are fitted on the selected train and test episodes, as the reference
fits them on everything it loaded.

Everything lives on the training device; a batch is two gathers, no DataLoader workers.
"""

from __future__ import annotations

import glob
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

__all__ = ["Demonstrations", "load_lerobot", "WindowedSplit", "split_episodes", "split_episode_files"]


@dataclass
class Demonstrations:
    """Every frame, episode-contiguous: ``obs`` ``(N, obs_dim)``, ``action`` ``(N, A)``."""

    obs: torch.Tensor
    action: torch.Tensor
    #: ``(E,)`` index of each episode's first frame, and its length
    episode_starts: torch.Tensor
    episode_lengths: torch.Tensor
    source: str
    #: ``(N,)`` 1 where a frame's action counts in the loss, 0 where it is masked out (``bc.loss_mask_key``);
    #: None: every frame counts
    loss_mask: Optional[torch.Tensor] = None

    @property
    def num_episodes(self) -> int:
        return int(self.episode_starts.numel())

    @property
    def obs_dim(self) -> int:
        return int(self.obs.shape[1])

    @property
    def action_dim(self) -> int:
        return int(self.action.shape[1])

    def frames_of(self, episodes: np.ndarray) -> torch.Tensor:
        """Every frame index of ``episodes``, for fitting stats on a subset."""
        return torch.cat(
            [
                torch.arange(int(self.episode_starts[e]), int(self.episode_starts[e] + self.episode_lengths[e]))
                for e in episodes
            ]
        )


def _parquet_files(directory: str) -> Tuple[list, str]:
    root = Path(directory).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"bc.dataset={directory!r} is not a directory")
    files = sorted(glob.glob(str(root / "data" / "**" / "*.parquet"), recursive=True))
    if not files:
        raise FileNotFoundError(
            f"bc.dataset={directory!r}: no data/**/*.parquet under {root}; expected a dataset "
            "written by scripts/record_demos.py"
        )
    return files, str(root)


def load_lerobot(directory: str, obs_key: str, action_key: str, mask_key: Optional[str] = None) -> Demonstrations:
    import pyarrow.parquet as pq

    files, root = _parquet_files(directory)
    columns = ["episode_index", "frame_index", obs_key, action_key] + ([mask_key] if mask_key is not None else [])
    tables = []
    for path in files:
        names = pq.read_schema(path).names
        missing = [c for c in columns if c not in names]
        if missing:
            raise KeyError(
                f"{path} has no column(s) {missing} (bc.obs_key={obs_key!r}, "
                f"bc.action_key={action_key!r}, bc.loss_mask_key={mask_key!r}); columns: {names}"
            )
        tables.append(pq.read_table(path, columns=columns))

    episode = np.concatenate([t.column("episode_index").to_numpy() for t in tables])
    frame = np.concatenate([t.column("frame_index").to_numpy() for t in tables])
    obs = np.concatenate([_stack(t, obs_key) for t in tables]).astype(np.float32)
    action = np.concatenate([_stack(t, action_key) for t in tables]).astype(np.float32)
    mask = None
    if mask_key is not None:
        mask = np.concatenate([t.column(mask_key).to_numpy() for t in tables]).astype(np.float32)
        if not np.isin(mask, (0.0, 1.0)).all():
            raise ValueError(f"{root}: bc.loss_mask_key={mask_key!r} holds values other than 0 and 1")

    order = np.lexsort((frame, episode))  # episode-major, frames in order
    episode, frame, obs, action = episode[order], frame[order], obs[order], action[order]
    mask = None if mask is None else mask[order]
    ids, starts, lengths = np.unique(episode, return_index=True, return_counts=True)
    expected = np.concatenate([np.arange(n) for n in lengths])
    if not np.array_equal(frame, expected):
        bad = int(ids[np.searchsorted(starts, np.flatnonzero(frame != expected)[0], "right") - 1])
        raise ValueError(f"{root}: episode {bad} has missing or duplicate frame_index values")
    if not (np.isfinite(obs).all() and np.isfinite(action).all()):
        raise ValueError(f"{root}: non-finite values in {obs_key!r} or {action_key!r}")

    return Demonstrations(
        obs=torch.from_numpy(obs),
        action=torch.from_numpy(action),
        episode_starts=torch.from_numpy(starts.astype(np.int64)),
        episode_lengths=torch.from_numpy(lengths.astype(np.int64)),
        source=root,
        loss_mask=None if mask is None else torch.from_numpy(mask),
    )


def _stack(table, key: str) -> np.ndarray:
    column = table.column(key).combine_chunks()
    if hasattr(column, "flatten"):  # fixed_size_list<float>[n]
        width = column.type.list_size
        return column.flatten().to_numpy(zero_copy_only=False).reshape(-1, width)
    return np.stack(column.to_numpy(zero_copy_only=False))


def split_episodes(
    num_episodes: int, num_demos: Optional[int], test_split: float, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Seeded ``(train, test)`` episode indices.

    * ``num_demos`` < the dataset: ``num_demos`` training episodes drawn at random, and
      ``ceil(test_split * num_demos)`` test episodes drawn from the ones left over;
    * ``num_demos`` null or equal to the dataset: every episode is used, and
      ``ceil(test_split * num_episodes)`` of them are held out for the test set.

    Asking for more demos than the dataset has, or leaving too few for the test set, raises.
    """
    order = np.random.default_rng(seed).permutation(num_episodes)
    if num_demos is None or num_demos == num_episodes:
        num_test = math.ceil(test_split * num_episodes)
        if not 1 <= num_test < num_episodes:
            raise ValueError(
                f"{num_episodes} episodes cannot hold out {num_test} test episodes and keep "
                "some for training"
            )
        return np.sort(order[num_test:]), np.sort(order[:num_test])
    if num_demos > num_episodes:
        raise ValueError(f"bc.num_demos={num_demos}, but the dataset has {num_episodes} episodes")
    num_test = math.ceil(test_split * num_demos)
    if num_demos + num_test > num_episodes:
        raise ValueError(
            f"bc.num_demos={num_demos} leaves {num_episodes - num_demos} unused episodes, fewer "
            f"than the {num_test} test episodes ceil(bc.test_split * num_demos) asks for"
        )
    return np.sort(order[:num_demos]), np.sort(order[num_demos : num_demos + num_test])


def split_episode_files(directory: str, num_demos: Optional[int], test_split: float, seed: int) -> Dict[str, list]:
    """The dataset's parquet files by what :func:`split_episodes` made of them -- ``train`` (the episodes BC trained
    on), ``test`` (its held-out test set), ``unused`` (drawn into neither, when ``num_demos`` is below the dataset) --
    each a sorted list of resolved paths. :func:`split_episodes` indexes the episodes in ``episode_index`` order, as
    :func:`load_lerobot` lays them out; one episode per file."""
    import pyarrow.parquet as pq

    files, root = _parquet_files(directory)
    by_index = {}
    for path in files:
        ids = np.unique(pq.read_table(path, columns=["episode_index"]).column("episode_index").to_numpy())
        if len(ids) != 1:
            raise ValueError(f"{path} holds episodes {ids.tolist()}: split_episode_files takes one episode per file")
        if int(ids[0]) in by_index:
            raise ValueError(f"{root}: episode {int(ids[0])} is in both {by_index[int(ids[0])]} and {path}")
        by_index[int(ids[0])] = str(Path(path).resolve())
    ordered = [by_index[i] for i in sorted(by_index)]
    train, test = split_episodes(len(ordered), num_demos, test_split, seed)
    taken = set(train.tolist()) | set(test.tolist())
    return {"train": sorted(ordered[i] for i in train), "test": sorted(ordered[i] for i in test),
            "unused": sorted(ordered[i] for i in range(len(ordered)) if i not in taken)}

class WindowedSplit:
    """The windows of a subset of episodes, as normalized tensors on ``device``.

    A window is ``(episode, offset)``: frame ``j`` of the window is episode frame
    ``clamp(offset + j, 0, length - 1)``, which is exactly the reference's edge padding.
    """

    def __init__(
        self,
        demos: Demonstrations,
        episodes: np.ndarray,
        normalizer,
        *,
        n_obs_steps: int,
        horizon: int,
        action_horizon: int,
        device,
        action_frame: str = "absolute",
    ) -> None:
        if len(episodes) == 0:
            raise ValueError("a split needs at least one episode")
        self.action_frame = action_frame
        self.n_obs_steps = n_obs_steps
        self.horizon = horizon
        self.sequence_length = n_obs_steps + horizon - 1
        self.device = torch.device(device)
        self.num_episodes = len(episodes)

        pad_before, pad_after = n_obs_steps - 1, action_horizon - 1
        starts, lengths, offsets = [], [], []
        for e in episodes:
            start = int(demos.episode_starts[e])
            length = int(demos.episode_lengths[e])
            first, last = -pad_before, length - self.sequence_length + pad_after
            count = last - first + 1
            if count < 1:
                raise ValueError(
                    f"episode {int(e)} has {length} frames, too short for a window of "
                    f"{self.sequence_length} with {pad_after} frames of end padding"
                )
            starts.append(np.full(count, start))
            lengths.append(np.full(count, length))
            offsets.append(np.arange(first, last + 1))
        as_tensor = lambda parts: torch.from_numpy(np.concatenate(parts)).to(self.device)
        self._start, self._length, self._offset = as_tensor(starts), as_tensor(lengths), as_tensor(offsets)

        with torch.no_grad():
            self._obs = normalizer.normalize(demos.obs.to(self.device), "obs")
            # per frame for the absolute action; per window (below) for the EE frame
            self._action = normalizer.normalize(demos.action.to(self.device), "action") if action_frame == "absolute" else None
        self._loss_mask = None if demos.loss_mask is None else demos.loss_mask.to(self.device)
        self._steps = torch.arange(self.sequence_length, device=self.device)
        self._normalizer = normalizer
        #: ``action_frame: ee_at_obs``: every window's label, raw units (normalized per batch, so
        #: the trainer can fit the action stats on them after building the splits)
        self.window_actions: Optional[torch.Tensor] = None
        if action_frame != "absolute":
            with torch.no_grad():
                self.window_actions = self.ee_frame_actions(demos, torch.arange(len(self), device=self.device))
        self._order: Optional[torch.Tensor] = None
        self._cursor = 0

    def __len__(self) -> int:
        return int(self._start.numel())

    def _frames(self, index: torch.Tensor) -> torch.Tensor:
        """``(B, sequence_length)`` dataset rows of the windows ``index``, edge-padded."""
        within = (self._offset[index, None] + self._steps).clamp(min=0)
        within = torch.minimum(within, self._length[index, None] - 1)
        return self._start[index, None] + within

    def ee_frame_actions(self, demos: "Demonstrations", index: torch.Tensor) -> torch.Tensor:
        """The windows' absolute actions in the EE frame of each window's last observed frame,
        raw units: ``(B, horizon, 7)`` (``action_frame: ee_at_obs``)."""
        from my_project.models.action_frame import ee_pose, to_ee_frame

        frames = self._frames(index)
        first_action = self.n_obs_steps - 1
        obs = demos.obs.to(self.device)[frames[:, first_action]]
        p, R = ee_pose(obs.double())
        actions = demos.action.to(self.device)[frames[:, first_action : first_action + self.horizon]]
        return to_ee_frame(p, R, actions.double()).float()

    def windows(self, index: torch.Tensor) -> Dict[str, torch.Tensor]:
        """``obs`` ``(B, n_obs_steps, obs_dim)`` and ``action`` ``(B, horizon, A)``, normalized
        (``A``: the network's action, 7 for ``action_frame: ee_at_obs``); with a loss mask also ``action_mask``
        ``(B, horizon)``, each label step's frame's (a padded step its edge frame's)."""
        frames = self._frames(index)
        first_action = self.n_obs_steps - 1
        if self.window_actions is not None:
            action = self._normalizer.normalize(self.window_actions[index], "action")
        else:
            action = self._action[frames[:, first_action : first_action + self.horizon]]
        out = {"obs": self._obs[frames[:, : self.n_obs_steps]], "action": action}
        if self._loss_mask is not None:
            out["action_mask"] = self._loss_mask[frames[:, first_action : first_action + self.horizon]]
        return out

    def batch(self, batch_size: int) -> Dict[str, torch.Tensor]:
        """The next ``batch_size`` windows of a shuffled pass; reshuffles when one ends."""
        picked = []
        need = batch_size
        while need:
            if self._order is None or self._cursor >= len(self):
                self._order = torch.randperm(len(self), device=self.device)
                self._cursor = 0
            take = self._order[self._cursor : self._cursor + need]
            self._cursor += take.numel()
            need -= take.numel()
            picked.append(take)
        return self.windows(torch.cat(picked))

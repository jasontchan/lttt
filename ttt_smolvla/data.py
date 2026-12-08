"""Paired same-pick-order episodes for in-context (TTT) training of SmolVLA."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

import torch
from torch.utils.data import Dataset

from lerobot.datasets import LeRobotDataset
from lerobot.datasets.episode_annotations import episodes_by_pick_order


def episode_step_frames(length: int, steps: int, stride: int, offset: int = 0) -> tuple[list[int], list[bool]]:
    """Frame indices of the ``steps`` timesteps of one episode, and whether each is inside the episode.

    Timesteps past the end are clamped to the last frame (their action chunk is then fully padded).
    """
    frames, valid = [], []
    for k in range(steps):
        f = offset + k * stride
        valid.append(f < length)
        frames.append(min(f, length - 1))
    return frames, valid


def load_episode_steps(
    dataset: LeRobotDataset, episode: int, steps: int, stride: int, offset: int = 0
) -> tuple[list[dict[str, Any]], list[bool]]:
    ep = dataset.meta.episodes[episode]
    start, length = int(ep["dataset_from_index"]), int(ep["length"])
    frames, valid = episode_step_frames(length, steps, stride, offset)
    return [dataset[start + f] for f in frames], valid


def stack_steps(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Stack per-timestep LeRobotDataset items into one sequence (leading time dim)."""
    out: dict[str, Any] = {}
    for key in items[0]:
        if key.startswith("observation.") or key.startswith("action"):
            out[key] = torch.stack([item[key] for item in items])
    out["task"] = [item["task"] for item in items]
    return out


class PairedEpisodeDataset(Dataset):
    """Each sample = T timesteps of a context episode + T timesteps of a target episode with the same pick order.

    ``loss_mask`` is False on context timesteps (no action loss) and on target timesteps past the end
    of the target episode. Every (target, context) ordered pair is reachable; ``__len__`` is the number
    of target episodes x ``pairs_per_target`` and the context is drawn at random each time.
    """

    def __init__(
        self,
        dataset: LeRobotDataset,
        steps_per_episode: int,
        stride: int,
        episodes: Sequence[int] | None = None,
        random_offset: bool = True,
        pairs_per_target: int = 1,
    ):
        self.dataset = dataset
        self.steps = steps_per_episode
        self.stride = stride
        self.random_offset = random_offset
        keep = None if episodes is None else set(episodes)
        groups = {
            order: [e for e in eps if keep is None or e in keep]
            for order, eps in episodes_by_pick_order(dataset.meta).items()
        }
        self.groups = {order: eps for order, eps in groups.items() if len(eps) >= 2}
        self.order_of = {e: order for order, eps in self.groups.items() for e in eps}
        self.targets = sorted(self.order_of)
        if not self.targets:
            raise ValueError("No pick order has at least 2 episodes; cannot build context/target pairs.")
        self.pairs_per_target = pairs_per_target

    def __len__(self) -> int:
        return len(self.targets) * self.pairs_per_target

    def _offset(self) -> int:
        return random.randrange(self.stride) if self.random_offset else 0

    def __getitem__(self, idx: int) -> dict[str, Any]:
        target = self.targets[idx % len(self.targets)]
        context = random.choice([e for e in self.groups[self.order_of[target]] if e != target])
        return self.make_pair(context, target, self._offset(), self._offset())

    def make_pair(self, context: int, target: int, ctx_offset: int = 0, tgt_offset: int = 0) -> dict[str, Any]:
        ctx_items, _ = load_episode_steps(self.dataset, context, self.steps, self.stride, ctx_offset)
        tgt_items, tgt_valid = load_episode_steps(self.dataset, target, self.steps, self.stride, tgt_offset)
        sample = stack_steps(ctx_items + tgt_items)
        sample["loss_mask"] = torch.tensor([False] * self.steps + tgt_valid)
        sample["context_episode"] = context
        sample["target_episode"] = target
        return sample


def collate_sequences(samples: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in samples[0].items():
        if torch.is_tensor(value):
            out[key] = torch.stack([s[key] for s in samples])
        else:
            out[key] = [s[key] for s in samples]
    return out

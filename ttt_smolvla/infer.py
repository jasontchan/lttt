"""Inference helpers: encode a demonstration episode into TTT fast weights, then act with them."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata

from .common import load_policy, prepare_sequence_batch
from .data import collate_sequences, load_episode_steps, stack_steps
from .model import TTTConfig, load_ttt


class TTTPolicyRunner:
    """A trained SmolVLA+TTT checkpoint plus the fast-weight state of one rollout."""

    def __init__(self, checkpoint: str | Path, ds_meta: LeRobotDatasetMetadata, device: str = "cuda"):
        checkpoint = Path(checkpoint)
        train_args = json.loads((checkpoint / "train_args.json").read_text())
        self.rename_map: dict[str, str] = json.loads(train_args["rename_map"])
        self.device = torch.device(device)
        self.policy, self.preprocessor, self.postprocessor = load_policy(
            checkpoint / "policy", ds_meta, self.rename_map, device, dataset_stats_for_processors=False
        )
        self.model, self.cfg = load_ttt(self.policy, checkpoint / "ttt")
        self.model.eval()
        self.policy.eval()
        self.fast_weights = None

    @property
    def ttt_cfg(self) -> TTTConfig:
        return self.cfg

    def reset(self) -> None:
        self.fast_weights = None

    @torch.no_grad()
    def encode_demo(self, dataset: LeRobotDataset, episode: int) -> None:
        """Run the demo episode through the model (inner loop only); no action is predicted or executed.

        The demo is laid out exactly like a training context: T timesteps from frame 0 every ``stride``
        frames, past-the-end timesteps clamped to the last frame, clean actions (``context_time``).
        """
        items, _ = load_episode_steps(dataset, episode, self.cfg.steps_per_episode, self.cfg.stride, 0)
        batch = collate_sequences([stack_steps(items)])
        inputs = prepare_sequence_batch(batch, self.policy, self.preprocessor, self.rename_map)
        times = torch.full(inputs["state"].shape[:2], self.cfg.context_time, device=self.device)
        _, self.fast_weights = self.model(
            **inputs, time=times, prev_fast_weights=self.fast_weights, return_fast_weights=True
        )

    @torch.no_grad()
    def act(self, frame: dict[str, Any], noise: Tensor | None = None) -> Tensor:
        """Predict one action chunk from a single observation and advance the fast weights by one step.

        ``frame``: observation tensors with a leading batch dim of 1 (e.g. from ``build_inference_frame``)
        and ``frame["task"]`` a string. Returns unnormalized actions of shape (chunk_size, action_dim).
        """
        batch = {k: v.unsqueeze(1) for k, v in frame.items() if torch.is_tensor(v)}
        batch["task"] = [[frame["task"]]]
        inputs = prepare_sequence_batch(batch, self.policy, self.preprocessor, self.rename_map, with_actions=False)
        inputs = {k: ([t[:, 0] for t in v] if isinstance(v, list) else v[:, 0]) for k, v in inputs.items()}
        if noise is not None:
            inputs["noise"] = noise
        actions, self.fast_weights = self.model.sample(
            **inputs, prev_fast_weights=self.fast_weights, return_fast_weights=True
        )
        return self.postprocessor(actions)[0]

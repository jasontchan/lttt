"""Policy/processor loading and (batch, time) batch preparation shared by training and inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets import LeRobotDatasetMetadata
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.processor.rename_processor import rename_batch_keys, rename_stats
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

# smolvla_base was pretrained with cameras named camera1..3; our dataset uses front/gripper.
DEFAULT_RENAME_MAP = {
    "observation.images.front": "observation.images.camera1",
    "observation.images.gripper": "observation.images.camera2",
}


def load_policy(
    policy_path: str | Path,
    ds_meta: LeRobotDatasetMetadata,
    rename_map: dict[str, str],
    device: str,
    dataset_stats_for_processors: bool,
    policy_overrides: dict[str, Any] | None = None,
):
    """Build a SmolVLA policy + processors the same way ``lerobot-train --policy.path=...`` does.

    ``dataset_stats_for_processors``: True when fine-tuning from a checkpoint trained on other data
    (normalization stats come from ``ds_meta``); False when loading our own checkpoint, whose saved
    processors already hold the right stats.
    """
    cfg = PreTrainedConfig.from_pretrained(str(policy_path))
    cfg.pretrained_path = str(policy_path)
    cfg.device = device
    for key, value in (policy_overrides or {}).items():
        setattr(cfg, key, value)
    policy = make_policy(cfg=cfg, ds_meta=ds_meta, rename_map=rename_map)

    pre_overrides: dict[str, Any] = {
        "device_processor": {"device": device},
        "rename_observations_processor": {"rename_map": rename_map},
    }
    post_overrides: dict[str, Any] = {}
    if dataset_stats_for_processors:
        stats = rename_stats(ds_meta.stats, rename_map)
        pre_overrides["normalizer_processor"] = {
            "stats": stats,
            "features": {**policy.config.input_features, **policy.config.output_features},
            "norm_map": policy.config.normalization_mapping,
        }
        post_overrides["unnormalizer_processor"] = {
            "stats": stats,
            "features": policy.config.output_features,
            "norm_map": policy.config.normalization_mapping,
        }
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=str(policy_path),
        preprocessor_overrides=pre_overrides,
        postprocessor_overrides=post_overrides,
    )
    return policy, preprocessor, postprocessor


def prepare_sequence_batch(
    batch: dict[str, Any],
    policy,
    preprocessor,
    rename_map: dict[str, str],
    with_actions: bool = True,
) -> dict[str, Any]:
    """Turn a (batch, time, ...) raw dataset/robot batch into SmolVLA inputs with a (batch, time) layout.

    Runs the regular LeRobot preprocessor (rename, normalize, tokenize, to device) on the flattened
    (batch * time) batch, then SmolVLA's own image/state/action preparation, then restores time.
    """
    state_key = "observation.state"
    batch_size, steps = batch[state_key].shape[:2]

    flat: dict[str, Any] = {}
    for key, value in batch.items():
        if torch.is_tensor(value) and value.ndim >= 2 and value.shape[:2] == (batch_size, steps):
            if key.startswith("observation.") or key.startswith("action"):
                flat[key] = value.flatten(0, 1)
    flat["task"] = [t for seq in batch["task"] for t in seq]
    for key, value in flat.items():
        if key.startswith("observation.images.") and value.dtype == torch.uint8:
            flat[key] = value.float() / 255.0
    if not with_actions:
        flat.pop("action", None)
        flat.pop("action_is_pad", None)

    processed = preprocessor(rename_batch_keys(flat, rename_map))

    images, img_masks = policy.prepare_images(processed)
    unflat = lambda t: t.unflatten(0, (batch_size, steps))  # noqa: E731
    out: dict[str, Any] = {
        "images": [unflat(img) for img in images],
        "img_masks": [unflat(mask) for mask in img_masks],
        "lang_tokens": unflat(processed[OBS_LANGUAGE_TOKENS]),
        "lang_masks": unflat(processed[OBS_LANGUAGE_ATTENTION_MASK]),
        "state": unflat(policy.prepare_state(processed)),
    }
    if with_actions:
        out["actions"] = unflat(policy.prepare_action(processed))
        out["action_is_pad"] = unflat(processed["action_is_pad"].bool())
    return out


def flow_times(policy, loss_mask_shape: tuple[int, int], context_steps: int, context_time: float, device) -> Tensor:
    """Flow-matching times (SmolVLA convention, 1 = noise): fixed for context steps, sampled for target steps."""
    batch_size, steps = loss_mask_shape
    times = torch.full((batch_size, steps), context_time, device=device)
    target_steps = steps - context_steps
    if target_steps > 0:
        sampled = policy.model.sample_time(batch_size * target_steps, device)
        times[:, context_steps:] = sampled.view(batch_size, target_steps)
    return times

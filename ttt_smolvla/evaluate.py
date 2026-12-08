"""Offline in-context check: does a same-order demo lower the target's flow-matching loss vs a different-order demo?

For each target episode we build two sequences that differ only in the context episode
(same pick order vs a different pick order) and evaluate the masked target loss with identical noise
and flow times. If the TTT memory carries pick-order information, ``matched`` < ``mismatched``.

    uv run python -m ttt_smolvla.evaluate \
        --checkpoint=outputs/train/smolvla_ttt_triblock/checkpoints/last \
        --dataset_repo_id=jasontchan/lttt-triblock-pp_20261207_173144 --episodes=100,101,102
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.factory import resolve_delta_timestamps

from .common import prepare_sequence_batch
from .data import PairedEpisodeDataset, collate_sequences
from .infer import TTTPolicyRunner


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset_repo_id", required=True)
    p.add_argument("--dataset_root", default=None)
    p.add_argument("--episodes", default="", help="Target episodes (default: train_args holdout, else 20 random).")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    random.seed(args.seed)
    ds_meta = LeRobotDatasetMetadata(args.dataset_repo_id, root=args.dataset_root)
    runner = TTTPolicyRunner(args.checkpoint, ds_meta, args.device)
    cfg, policy = runner.cfg, runner.policy
    dataset = LeRobotDataset(
        args.dataset_repo_id, root=args.dataset_root,
        delta_timestamps=resolve_delta_timestamps(policy.config, ds_meta, runner.rename_map),
    )
    pairs = PairedEpisodeDataset(dataset, cfg.steps_per_episode, cfg.stride, random_offset=False)

    train_args = json.loads((Path(args.checkpoint) / "train_args.json").read_text())
    spec = args.episodes or train_args.get("holdout_episodes", "")
    targets = [int(x) for x in spec.split(",") if x.strip()] or random.sample(pairs.targets, min(20, len(pairs.targets)))

    T = cfg.steps_per_episode
    rows = []
    for target in targets:
        order = pairs.order_of.get(target)
        if order is None:
            print(f"episode {target}: its pick order has no other episode, skipped")
            continue
        matched = random.choice([e for e in pairs.groups[order] if e != target])
        mismatched = random.choice([e for o, eps in pairs.groups.items() if o != order for e in eps])
        gen = torch.Generator(device="cpu").manual_seed(args.seed * 100003 + target)
        noise = torch.randn((1, 2 * T, policy.config.chunk_size, policy.config.max_action_dim), generator=gen)
        tgt_times = policy.model.sample_time(T, "cpu")  # same draw reused for both conditions
        losses = {}
        for name, context in (("matched", matched), ("mismatched", mismatched)):
            batch = collate_sequences([pairs.make_pair(context, target)])
            inputs = prepare_sequence_batch(batch, policy, runner.preprocessor, runner.rename_map)
            times = torch.full((1, 2 * T), cfg.context_time)
            times[0, T:] = tgt_times
            with torch.no_grad():
                loss = runner.model(
                    **inputs, time=times.to(runner.device), noise=noise.to(runner.device),
                    loss_mask=batch["loss_mask"].to(runner.device),
                )
            losses[name] = loss.item()
        rows.append((target, order, losses["matched"], losses["mismatched"]))
        print(f"episode {target} ({order}): matched={losses['matched']:.4f} mismatched={losses['mismatched']:.4f}")

    if rows:
        m = sum(r[2] for r in rows) / len(rows)
        mm = sum(r[3] for r in rows) / len(rows)
        wins = sum(r[2] < r[3] for r in rows)
        print(f"\nmean target loss: matched={m:.4f} mismatched={mm:.4f} "
              f"(matched lower in {wins}/{len(rows)} episodes)")


if __name__ == "__main__":
    main()

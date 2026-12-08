"""Train SmolVLA + RoboTTT on paired same-pick-order episodes (robot-to-robot in-context learning).

Example (training machine, Python 3.12, `uv sync --all-packages --extra smolvla --extra training`):

    uv run python -m ttt_smolvla.train \
        --dataset_repo_id=jasontchan/lttt-triblock-pp_20261207_173144 \
        --policy_path=lerobot/smolvla_base \
        --output_dir=outputs/train/smolvla_ttt_triblock \
        --steps=20000 --batch_size=2
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.factory import resolve_delta_timestamps

from .common import DEFAULT_RENAME_MAP, flow_times, load_policy, prepare_sequence_batch
from .data import PairedEpisodeDataset, collate_sequences
from .model import TTTConfig, build_robo_ttt, save_ttt


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset_repo_id", required=True)
    p.add_argument("--dataset_root", default=None)
    p.add_argument("--policy_path", default="lerobot/smolvla_base",
                   help="Slow-weight init: smolvla_base or a vanilla fine-tuned SmolVLA checkpoint.")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--rename_map", default=json.dumps(DEFAULT_RENAME_MAP))
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch_size", type=int, default=2, help="Episode *pairs* per step (each = 2*T SmolVLA samples).")
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--save_freq", type=int, default=5000)
    p.add_argument("--log_freq", type=int, default=50)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--holdout_episodes", default="", help="Comma-separated episode indices never used for training.")
    # optimizer (defaults: SmolVLA preset for slow weights)
    p.add_argument("--lr", type=float, default=None, help="Slow-weight peak LR (default: policy preset, 1e-4).")
    p.add_argument("--ttt_lr", type=float, default=3e-4, help="Peak LR for the newly initialized TTT modules.")
    p.add_argument("--warmup_steps", type=int, default=1000)
    p.add_argument("--decay_lr", type=float, default=2.5e-6)
    # SmolVLA trainability
    p.add_argument("--freeze_vision_encoder", type=lambda s: s.lower() == "true", default=True)
    p.add_argument("--train_expert_only", type=lambda s: s.lower() == "true", default=True)
    # TTT
    p.add_argument("--ttt_layers", default="8", help="Comma-separated action-expert layer indices.")
    p.add_argument("--memory_hidden_mult", type=float, default=2.0)
    p.add_argument("--context_time", type=float, default=0.0)
    p.add_argument("--steps_per_episode", type=int, default=None,
                   help="T timesteps per episode (default: ceil(longest episode / stride)).")
    p.add_argument("--stride", type=int, default=None, help="Frames between timesteps (default: policy n_action_steps).")
    p.add_argument("--tbptt_step_size", type=int, default=None)
    p.add_argument("--no_random_offset", action="store_true")
    p.add_argument("--wandb_project", default=None)
    p.add_argument("--push_repo_id", default=None, help="Upload the final checkpoint to this HF model repo.")
    return p.parse_args(argv)


def lr_lambda(warmup: int, total: int, floor_ratio: float):
    def fn(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(warmup, 1)
        progress = min(1.0, (step - warmup) / max(total - warmup, 1))
        return floor_ratio + (1 - floor_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    return fn


def save_checkpoint(out_dir: Path, step: int, policy, preprocessor, postprocessor, model, ttt_cfg, args) -> Path:
    ckpt = out_dir / "checkpoints" / f"{step:06d}"
    policy.save_pretrained(ckpt / "policy")
    preprocessor.save_pretrained(ckpt / "policy")
    postprocessor.save_pretrained(ckpt / "policy")
    save_ttt(model, ttt_cfg, ckpt / "ttt")
    (ckpt / "train_args.json").write_text(json.dumps(vars(args), indent=2))
    last = out_dir / "checkpoints" / "last"
    if last.is_symlink() or last.exists():
        last.unlink()
    last.symlink_to(ckpt.name)
    logging.info(f"saved checkpoint {ckpt}")
    return ckpt


def main(argv=None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    torch.manual_seed(args.seed)
    rename_map = json.loads(args.rename_map)
    out_dir = Path(args.output_dir)
    if (out_dir / "checkpoints").exists():
        raise FileExistsError(f"{out_dir} already has checkpoints; pick a new --output_dir.")

    ds_meta = LeRobotDatasetMetadata(args.dataset_repo_id, root=args.dataset_root)
    policy, preprocessor, postprocessor = load_policy(
        args.policy_path, ds_meta, rename_map, args.device, dataset_stats_for_processors=True,
        policy_overrides={
            "freeze_vision_encoder": args.freeze_vision_encoder,
            "train_expert_only": args.train_expert_only,
        },
    )
    stride = args.stride or policy.config.n_action_steps
    longest = max(int(n) for n in ds_meta.episodes["length"])
    steps_per_episode = args.steps_per_episode or math.ceil(longest / stride)
    ttt_cfg = TTTConfig(
        layers=[int(x) for x in args.ttt_layers.split(",")],
        memory_hidden_mult=args.memory_hidden_mult,
        context_time=args.context_time,
        steps_per_episode=steps_per_episode,
        stride=stride,
        tbptt_step_size=args.tbptt_step_size,
    )
    model = build_robo_ttt(policy, ttt_cfg)
    model.train()

    holdout = {int(x) for x in args.holdout_episodes.split(",") if x.strip()}
    train_eps = [e for e in range(ds_meta.total_episodes) if e not in holdout]
    delta_timestamps = resolve_delta_timestamps(policy.config, ds_meta, rename_map)
    dataset = LeRobotDataset(args.dataset_repo_id, root=args.dataset_root, delta_timestamps=delta_timestamps)
    pairs = PairedEpisodeDataset(
        dataset, steps_per_episode, stride, episodes=train_eps,
        random_offset=not args.no_random_offset,
        pairs_per_target=max(1, 1000 // max(1, len(train_eps))),
    )
    loader = DataLoader(
        pairs, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        collate_fn=collate_sequences, drop_last=True, persistent_workers=args.num_workers > 0,
        pin_memory=args.device.startswith("cuda"),
    )
    logging.info(
        f"T={steps_per_episode} steps/episode, stride={stride}, "
        f"{2 * steps_per_episode * args.batch_size} SmolVLA samples per step, "
        f"orders: { {o: len(e) for o, e in pairs.groups.items()} }, holdout={sorted(holdout)}"
    )

    slow = [p for p in policy.parameters() if p.requires_grad]
    fast = list(model.ttt_wrappers.parameters())
    pcfg = policy.config
    peak_lr = args.lr or pcfg.optimizer_lr
    optimizer = torch.optim.AdamW(
        [{"params": slow, "lr": peak_lr}, {"params": fast, "lr": args.ttt_lr}],
        betas=tuple(pcfg.optimizer_betas), eps=pcfg.optimizer_eps, weight_decay=pcfg.optimizer_weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda(args.warmup_steps, args.steps, args.decay_lr / peak_lr)
    )
    grad_clip = pcfg.optimizer_grad_clip_norm
    logging.info(f"trainable: slow={sum(p.numel() for p in slow):,} ttt={sum(p.numel() for p in fast):,}")

    wandb_run = None
    if args.wandb_project:
        import wandb

        wandb_run = wandb.init(project=args.wandb_project, config={**vars(args), "ttt": vars(ttt_cfg)})

    device = torch.device(args.device)
    data_iter = iter(loader)
    step, t0 = 0, time.perf_counter()
    while step < args.steps:
        optimizer.zero_grad(set_to_none=True)
        loss_value = 0.0
        for _ in range(args.grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)
            inputs = prepare_sequence_batch(batch, policy, preprocessor, rename_map)
            loss_mask = batch["loss_mask"].to(device)
            times = flow_times(policy, loss_mask.shape, steps_per_episode, ttt_cfg.context_time, device)
            loss = model(**inputs, time=times, loss_mask=loss_mask)
            (loss / args.grad_accum).backward()
            loss_value += loss.item() / args.grad_accum
        grad_norm = torch.nn.utils.clip_grad_norm_(slow + fast, grad_clip)
        optimizer.step()
        scheduler.step()
        step += 1

        if step % args.log_freq == 0 or step == 1:
            scales = [w.memory_out_layerscale.tanh().abs().mean().item() for w in model.ttt_wrappers]
            metrics = {
                "loss": loss_value, "grad_norm": grad_norm.item(), "lr": scheduler.get_last_lr()[0],
                "ttt_lr": scheduler.get_last_lr()[1], "memory_gate": sum(scales) / len(scales),
                "s_per_step": (time.perf_counter() - t0) / (args.log_freq if step > 1 else 1),
            }
            logging.info(f"step {step} " + " ".join(f"{k}={v:.4g}" for k, v in metrics.items()))
            if wandb_run:
                wandb_run.log(metrics, step=step)
            t0 = time.perf_counter()

        if step % args.save_freq == 0 or step == args.steps:
            ckpt = save_checkpoint(out_dir, step, policy, preprocessor, postprocessor, model, ttt_cfg, args)

    if args.push_repo_id:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.push_repo_id, exist_ok=True)
        api.upload_folder(repo_id=args.push_repo_id, folder_path=str(ckpt))
        logging.info(f"pushed {ckpt} to {args.push_repo_id}")


if __name__ == "__main__":
    main()

"""Sanity checks for a SmolVLA+TTT checkpoint (runs on CPU in a few minutes with a small T).

1. Carry-over: one training-style forward over [context; target] gives the same target loss as encoding
   the context first (``encode_demo`` path) and continuing from its fast weights. This is what makes
   inference (demo first, then act) match training.
2. The context matters: swapping the context episode changes the target loss (memory gate amplified).
3. Gradients from the target-only loss reach the TTT memory parameters through the fast weights.
4. ``encode_demo`` + ``act`` produce an action chunk and advance the memory by one step per chunk.

    uv run python -m ttt_smolvla.sanity_check --checkpoint=<ckpt> --dataset_repo_id=<repo> [--device=cpu]
"""

from __future__ import annotations

import argparse
import dataclasses

import torch

from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.factory import resolve_delta_timestamps

from .common import prepare_sequence_batch
from .data import PairedEpisodeDataset, collate_sequences
from .infer import TTTPolicyRunner


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset_repo_id", required=True)
    p.add_argument("--dataset_root", default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps_per_episode", type=int, default=2, help="Small T keeps this fast.")
    args = p.parse_args(argv)

    ds_meta = LeRobotDatasetMetadata(args.dataset_repo_id, root=args.dataset_root)
    runner = TTTPolicyRunner(args.checkpoint, ds_meta, args.device)
    runner.cfg = dataclasses.replace(runner.cfg, steps_per_episode=args.steps_per_episode)
    policy, model, cfg, T = runner.policy, runner.model, runner.cfg, args.steps_per_episode
    dataset = LeRobotDataset(
        args.dataset_repo_id, root=args.dataset_root,
        delta_timestamps=resolve_delta_timestamps(policy.config, ds_meta, runner.rename_map),
    )
    pairs = PairedEpisodeDataset(dataset, T, cfg.stride, random_offset=False)
    target = pairs.targets[0]
    order = pairs.order_of[target]
    same = next(e for e in pairs.groups[order] if e != target)
    other = next(e for o, eps in pairs.groups.items() if o != order for e in eps)
    dev = runner.device

    # Amplify the memory gate so differences are far above float noise (restored afterwards).
    saved_scales = [w.memory_out_layerscale.detach().clone() for w in model.ttt_wrappers]
    for w in model.ttt_wrappers:
        w.memory_out_layerscale.data.fill_(1.0)

    gen = torch.Generator().manual_seed(0)
    noise = torch.randn((1, 2 * T, policy.config.chunk_size, policy.config.max_action_dim), generator=gen).to(dev)
    times = torch.cat([torch.full((T,), cfg.context_time), torch.linspace(0.2, 0.8, T)]).unsqueeze(0).to(dev)

    def inputs_for(context):
        batch = collate_sequences([pairs.make_pair(context, target)])
        return prepare_sequence_batch(batch, policy, runner.preprocessor, runner.rename_map), batch["loss_mask"].to(dev)

    def sl(x, s):  # slice the time dim of every input
        return {k: ([t[:, s] for t in v] if isinstance(v, list) else v[:, s]) for k, v in x.items()}

    with torch.no_grad():
        inputs, mask = inputs_for(same)
        full = model(**inputs, time=times, noise=noise, loss_mask=mask).item()
        _, fw = model(**sl(inputs, slice(0, T)), time=times[:, :T], noise=noise[:, :T], return_fast_weights=True)
        split = model(**sl(inputs, slice(T, None)), time=times[:, T:], noise=noise[:, T:],
                      loss_mask=mask[:, T:], prev_fast_weights=fw, return_fast_weights=False).item()
        print(f"[1] carry-over: one pass={full:.6f}  encode-then-continue={split:.6f}")
        assert abs(full - split) < 1e-3 * max(1.0, abs(full)), "context carry-over mismatch"

        other_inputs, other_mask = inputs_for(other)
        swapped = model(**other_inputs, time=times, noise=noise, loss_mask=other_mask).item()
        print(f"[2] target loss with same-order context={full:.6f}, other-order context={swapped:.6f}")
        assert abs(full - swapped) > 1e-6, "context had no effect on the target loss"

    model.zero_grad(set_to_none=True)
    loss = model(**inputs, time=times, noise=noise, loss_mask=mask)
    loss.backward()
    qkv_grad = sum(w.memory.to_qkv[1].weight.grad.abs().sum().item() for w in model.ttt_wrappers)
    mem_grad = sum(p.grad.abs().sum().item() for w in model.ttt_wrappers for p in w.memory.memory.parameters())
    print(f"[3] grad |dL/d to_qkv|={qkv_grad:.3e}  |dL/d memory net|={mem_grad:.3e}")
    assert qkv_grad > 0 and mem_grad > 0, "no gradient reached the TTT memory"
    model.zero_grad(set_to_none=True)

    for w, s in zip(model.ttt_wrappers, saved_scales, strict=True):
        w.memory_out_layerscale.data.copy_(s)

    runner.reset()
    runner.encode_demo(dataset, same)
    step_after_demo = runner.fast_weights[0].step
    item = dataset[int(ds_meta.episodes[target]["dataset_from_index"])]
    frame = {k: v[-1:] if v.ndim in (2, 4) and k.startswith("observation.") else v
             for k, v in item.items() if torch.is_tensor(v) and k.startswith("observation.")}
    frame = {k: (v if v.shape[0] == 1 else v.unsqueeze(0)).to(dev) for k, v in frame.items()}
    frame["task"] = item["task"]
    chunk = runner.act(frame)
    print(f"[4] act -> chunk {tuple(chunk.shape)}, memory step {step_after_demo} -> {runner.fast_weights[0].step}")
    assert chunk.shape == (policy.config.chunk_size, policy.config.action_feature.shape[0])
    assert runner.fast_weights[0].step == step_after_demo + 1
    print("all sanity checks passed")


if __name__ == "__main__":
    main()

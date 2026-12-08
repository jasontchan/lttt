# SmolVLA + RoboTTT (robot-to-robot in-context imitation)

Trains SmolVLA with a RoboTTT test-time-training memory so that, after watching one demonstration
episode, the policy repeats that episode's cube pick order (RGY, RYG, ...). Episodes are paired by the
`pick_order` annotation in `meta/episodes`.

## How it works

| | TTT inner loop (memory) | Flow-matching action loss |
|---|---|---|
| Context (demo) timesteps | on | masked |
| Target timesteps | on | on |
| Inference: demo | on (demo actions are fed, never executed) | — |
| Inference: robot | on | — |

* **Sample** = `T` timesteps of a context episode, then `T` timesteps of a different target episode with
  the same pick order. Fast weights are **not reset** between them. Each timestep is one ordinary
  SmolVLA sample (observation at frame `f`, action chunk `[f, f+50)`), with `f = offset + k * stride`.
* **Memory location**: the MLP of action-expert layer 8 (configurable `--ttt_layers`). It sees the
  action tokens after they have attended to cameras, language and state. Its output is added through a
  `tanh(layerscale)` gate initialised near 0, so training starts from exactly the pretrained SmolVLA.
* **Outer loop**: loss only on valid target timesteps. Gradients reach the context timesteps through
  the differentiable fast-weight updates, which teaches the model what to store.
* **Context actions are clean** (flow time 0) in training *and* inference, since the demo's recorded
  actions are available at inference.
* **Inference**: `encode_demo` runs the demo laid out exactly like a training context. The robot then
  replans every `stride` (= 50) frames, and each prediction advances the memory by one step, exactly
  matching the training layout. `sanity_check.py` verifies that "encode demo, then continue" equals
  training's single pass.

Defaults for this dataset: `stride = 50` (= `n_action_steps`); `T = ceil(837 / 50) = 17` steps per
episode (longest episode), so one pair = 34 SmolVLA samples, and `--batch_size=2` is 68 samples per
step (about vanilla batch 64). Shorter episodes are padded with their last frame. Those steps are
masked out of the loss but still pass through the memory, the same way at inference.

## Commands (training machine, Python 3.12)

```bash
uv sync --all-packages --extra smolvla --extra training
```

Train (hold out a few episodes for the offline check):

```bash
uv run python -m ttt_smolvla.train \
  --dataset_repo_id=jasontchan/lttt-triblock-pp_20261207_173144 \
  --policy_path=lerobot/smolvla_base \
  --output_dir=outputs/train/smolvla_ttt_triblock \
  --steps=20000 --batch_size=2 --save_freq=5000 \
  --holdout_episodes=5,23,41,59,77,95 \
  --wandb_project=lttt
```

* `--policy_path=jasontchan/smolvla_triblock` starts the slow weights from your vanilla fine-tune.
  The policy then already does the task, and training mostly has to learn to use the memory.
* Out of GPU memory: `--batch_size=1 --grad_accum=2`, or `--tbptt_step_size=17` (no gradient flows
  between context and target, which defeats the purpose, so prefer smaller batches).
* `memory_gate` in the logs is the mean `tanh(layerscale)`. If it stays near 1e-4, the policy is
  ignoring the memory.

Offline check, same-order vs different-order demo on held-out targets (no robot needed):

```bash
uv run python -m ttt_smolvla.evaluate \
  --checkpoint=outputs/train/smolvla_ttt_triblock/checkpoints/last \
  --dataset_repo_id=jasontchan/lttt-triblock-pp_20261207_173144
```

In-context learning shows up as `matched` < `mismatched`.

Wiring checks (CPU, a few minutes):

```bash
uv run python -m ttt_smolvla.sanity_check \
  --checkpoint=outputs/train/smolvla_ttt_triblock/checkpoints/last \
  --dataset_repo_id=jasontchan/lttt-triblock-pp_20261207_173144
```

On the robot: show a demo with a given order, then act:

```bash
uv run python -m ttt_smolvla.run_robot \
  --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=<follower id> \
  --robot.cameras="{front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, gripper: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}}" \
  --checkpoint=outputs/train/smolvla_ttt_triblock/checkpoints/last \
  --dataset_repo_id=jasontchan/lttt-triblock-pp_20261207_173144 \
  --pick_order=RYG --duration_s=60
```

Use `--demo_episode=<i>` to pick a specific demo, ideally a held-out one.

## Files

* `model.py`: memory placement, `TTTConfig`, save/load of the TTT weights.
* `data.py`: same-order episode pairing and timestep layout.
* `common.py`: policy/processor loading (same as `lerobot-train --policy.path`), (batch, time) preprocessing.
* `train.py`, `evaluate.py`, `sanity_check.py`, `infer.py` (`TTTPolicyRunner`), `run_robot.py`.

Checkpoint layout: `checkpoints/<step>/policy` (standard LeRobot SmolVLA dir with processors),
`checkpoints/<step>/ttt` (memory config + weights), `train_args.json`.

Not supported yet: resuming a run, multi-GPU.

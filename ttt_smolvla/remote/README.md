# Remote inference: policy on the GPU machine, robot on the robot computer

```
robot computer                               GPU machine
┌──────────────────────────┐   SSH tunnel    ┌──────────────────────────────────┐
│ client.py                │ ──observation──▶│ server.py                        │
│  robot.get_observation() │                 │  vanilla SmolVLA  or  SmolVLA+TTT │
│  execute 50 actions @30Hz│ ◀──50 actions── │  (TTT: demo encoded at reset)     │
└──────────────────────────┘                 └──────────────────────────────────┘
```

Control is **synchronous and identical for both policies**: observe → server predicts a chunk →
execute its first 50 actions (`stride`) → observe again. For TTT that is exactly one memory step per
chunk, as in training. The robot holds still while it waits for the server; `round_trip` in the
client log is that pause. It is roughly GPU inference plus image transfer.

I didn't use LeRobot's own `async_inference`, for three reasons. It requests chunks early, skips
similar observations and blends overlapping chunks, which breaks TTT's one-step-per-chunk alignment.
It has no notion of a demo. And it unpickles network data.

## 1. GPU machine: start a server

Each server serves one policy. Use a different port to run both at once.

```bash
# SmolVLA + TTT
uv run python -m ttt_smolvla.remote.server --policy=ttt --port=8765 \
  --checkpoint=outputs/train/smolvla_ttt_triblock/checkpoints/last \
  --dataset_repo_id=jasontchan/lttt-triblock-pp_20261207_173144
```

```bash
# vanilla SmolVLA: a lerobot-train dir (.../checkpoints/last/pretrained_model) or a Hub repo id
uv run python -m ttt_smolvla.remote.server --policy=vanilla --port=8766 \
  --checkpoint=outputs/train/smolvla_triblock/checkpoints/last/pretrained_model \
  --dataset_repo_id=jasontchan/lttt-triblock-pp_20261207_173144
```

`--dataset_repo_id` must be the dataset the policy was trained on. The server uses it for camera and
joint names, the instruction text, and the demo episodes; for the speclang model, pass the speclang
dataset. The server listens on `127.0.0.1` only. Use `--host=0.0.0.0` only on a trusted LAN: the
connection is unauthenticated and unencrypted.

## 2. Robot computer: open an SSH tunnel to the GPU machine

```bash
ssh -N -L 8765:localhost:8765 -L 8766:localhost:8766 jason@<gpu-machine-address>
```

Leave it running. The client then talks to `127.0.0.1:8765` (TTT) or `127.0.0.1:8766` (vanilla), and
SSH encrypts the traffic.

## 3. Robot computer: test without moving the robot (dry run)

This replays a recorded episode's observations through the server and reports the error against the
recorded actions. It's a good check of the tunnel, latency and camera/joint names:

```bash
python -m ttt_smolvla.remote.client --server=127.0.0.1:8765 \
  --dry_run_episode=5 --pick_order=RGY \
  --dataset_repo_id=jasontchan/lttt-triblock-pp_20261207_173144
```

## 4. Robot computer: run on the robot

```bash
python -m ttt_smolvla.remote.client --server=127.0.0.1:8765 \
  --robot.type=so101_follower --robot.port=<follower port> --robot.id=<follower id> \
  --robot.cameras="{front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, gripper: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}}" \
  --pick_order=RYG --duration_s=60
```

* Use the same `--robot.*` arguments as when you recorded. The camera names (`front`, `gripper`) and
  resolution must match the dataset; the server rejects mismatches with a clear error.
* `--pick_order=RYG` makes the server pick a random demo episode with that order. Use
  `--demo_episode=<i>` for a specific (ideally held-out) one.
  * TTT: the demo is encoded into memory before the robot moves.
  * Vanilla: the demo's frames are ignored, but its instruction is used. For the speclang model
    that is the explicit order sentence; for the generic model it's the generic sentence.
  * `--task="..."` overrides the instruction.
* Every client run starts a fresh session: memory reset and new demo. Stop with Ctrl+C; the robot
  disconnects cleanly.
* `--robot.max_relative_target=<n>` caps how far each joint can move per command. It's a sensible
  safety net for first runs.
* Slow link? `--image_encoding=jpeg` sends about 5× less data than the default PNG, but it's lossy.

The robot computer needs this repo and LeRobot with the hardware extras. It doesn't need a GPU.

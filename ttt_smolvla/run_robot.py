"""Run a SmolVLA+TTT checkpoint on the robot after showing it one demonstration episode.

1. The demo episode (from the dataset) is encoded into the TTT fast weights. Nothing is executed.
2. The robot then acts: every ``stride`` frames it takes an observation, predicts a chunk (which also
   advances the fast weights by one step, as in training) and executes the first ``stride`` actions.

Pick the demo by episode index or by pick order (a random episode with that order is used):

    uv run python -m ttt_smolvla.run_robot \
        --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=<follower id> \
        --robot.cameras="{front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, \
                          gripper: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}}" \
        --checkpoint=outputs/train/smolvla_ttt_triblock/checkpoints/last \
        --dataset_repo_id=jasontchan/lttt-triblock-pp_20261207_173144 \
        --pick_order=RYG --duration_s=60

Camera names and order must match the dataset (front, gripper).
"""

import logging
import random
import time
from dataclasses import dataclass

import torch

from lerobot.cameras import CameraConfig  # noqa: F401
from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.configs import parser
from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.episode_annotations import episodes_by_pick_order, normalize_pick_order
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.policies.utils import build_inference_frame, make_robot_action
from lerobot.robots import RobotConfig, make_robot_from_config, so_follower  # noqa: F401
from lerobot.utils.robot_utils import precise_sleep

from .infer import TTTPolicyRunner


@dataclass
class RunConfig:
    robot: RobotConfig
    checkpoint: str
    dataset_repo_id: str
    dataset_root: str | None = None
    # Demo selection: an episode index, or a pick order (random episode with that order).
    demo_episode: int | None = None
    pick_order: str | None = None
    # Instruction given to the policy; defaults to the demo episode's task.
    task: str | None = None
    duration_s: float = 60.0
    device: str = "cuda"
    seed: int | None = None


@parser.wrap()
def run(cfg: RunConfig) -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    if cfg.seed is not None:
        random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)

    ds_meta = LeRobotDatasetMetadata(cfg.dataset_repo_id, root=cfg.dataset_root)
    runner = TTTPolicyRunner(cfg.checkpoint, ds_meta, cfg.device)
    dataset = LeRobotDataset(
        cfg.dataset_repo_id, root=cfg.dataset_root,
        delta_timestamps=resolve_delta_timestamps(runner.policy.config, ds_meta, runner.rename_map),
    )

    if (cfg.demo_episode is None) == (cfg.pick_order is None):
        raise ValueError("Pass exactly one of --demo_episode or --pick_order.")
    if cfg.pick_order is not None:
        order = normalize_pick_order(cfg.pick_order)
        candidates = episodes_by_pick_order(ds_meta)[order]
        if not candidates:
            raise ValueError(f"No episode with pick order {order} in {cfg.dataset_repo_id}.")
        demo = random.choice(candidates)
    else:
        demo = cfg.demo_episode
    demo_order = ds_meta.episodes[demo].get("pick_order")
    task = cfg.task or ds_meta.episodes[demo]["tasks"][0]
    logging.info(f"demo episode {demo} (pick order {demo_order}); task: {task!r}")

    t0 = time.perf_counter()
    runner.encode_demo(dataset, demo)
    logging.info(f"encoded demo into fast weights in {time.perf_counter() - t0:.1f}s")

    robot = make_robot_from_config(cfg.robot)
    robot.connect()
    fps, stride = ds_meta.fps, runner.cfg.stride
    try:
        start = time.perf_counter()
        while time.perf_counter() - start < cfg.duration_s:
            obs = robot.get_observation()
            frame = build_inference_frame(obs, runner.device, ds_meta.features, task, robot.name)
            chunk = runner.act(frame)  # (chunk_size, action_dim), unnormalized
            for action in chunk[:stride]:
                tick = time.perf_counter()
                robot.send_action(make_robot_action(action.unsqueeze(0), ds_meta.features))
                precise_sleep(max(0.0, 1 / fps - (time.perf_counter() - tick)))
    finally:
        robot.disconnect()


if __name__ == "__main__":
    run()

"""Robot-side client: streams observations to the GPU policy server and executes the returned actions.

Synchronous loop, the same for vanilla and TTT policies: observe -> request -> execute ``stride``
actions at the dataset fps -> observe again. The robot holds its last position while it waits for
the server. ``round_trip`` in the logs is that pause.

Real robot (with an SSH tunnel to the GPU machine on localhost:8765, see ttt_smolvla/remote/README.md):

    python -m ttt_smolvla.remote.client \
        --robot.type=so101_follower --robot.port=/dev/tty.usbmodemXXXX --robot.id=<follower id> \
        --robot.cameras="{front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, \
                          gripper: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}}" \
        --pick_order=RYG --duration_s=60

Dry run without a robot (replays a recorded episode's observations, executes nothing, and reports the
error against the recorded actions):

    python -m ttt_smolvla.remote.client --dry_run_episode=12 --pick_order=RYG \
        --dataset_repo_id=jasontchan/lttt-triblock-pp_20261207_173144
"""

import logging
import socket
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from lerobot.cameras import CameraConfig  # noqa: F401
from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.configs import parser
from lerobot.robots import RobotConfig, make_robot_from_config, so_follower  # noqa: F401
from lerobot.utils.robot_utils import precise_sleep

from .protocol import recv_message, send_message, split_observation

log = logging.getLogger("ttt_smolvla.client")


@dataclass
class ClientConfig:
    robot: RobotConfig | None = None
    server: str = "127.0.0.1:8765"
    # Demo for the TTT policy (also selects the instruction for either policy): one of these, or neither.
    demo_episode: int | None = None
    pick_order: str | None = None
    # Instruction override; default is the demo episode's task (or the dataset's only task).
    task: str | None = None
    duration_s: float = 60.0
    # png (lossless, default) | jpeg (smaller, lossy) | raw
    image_encoding: str = "png"
    # Dry run: replay this episode of the dataset instead of using a robot.
    dry_run_episode: int | None = None
    dataset_repo_id: str | None = None
    dataset_root: str | None = None


class PolicyClient:
    def __init__(self, address: str, image_encoding: str):
        host, port = address.rsplit(":", 1)
        self.sock = socket.create_connection((host, int(port)), timeout=300)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.image_encoding = image_encoding
        self.step = 0

    def _call(self, header: dict[str, Any], arrays=None) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        send_message(self.sock, header, arrays, image_encoding=self.image_encoding)
        reply, reply_arrays = recv_message(self.sock)
        if reply.get("type") == "error":
            raise RuntimeError(f"server error: {reply['message']}")
        return reply, reply_arrays

    def reset(self, **kwargs) -> dict[str, Any]:
        self.step = 0
        info, _ = self._call({"type": "reset", **{k: v for k, v in kwargs.items() if v is not None}})
        return info

    def act(self, observation: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
        scalars, images = split_observation(observation)
        t0 = time.perf_counter()
        reply, arrays = self._call({"type": "act", "scalars": scalars, "step": self.step}, images)
        reply["round_trip_s"] = time.perf_counter() - t0
        self.step += 1
        return arrays["actions"], reply

    def close(self) -> None:
        try:
            send_message(self.sock, {"type": "bye"})
        finally:
            self.sock.close()


def run_robot(cfg: ClientConfig, client: PolicyClient, info: dict[str, Any]) -> None:
    robot = make_robot_from_config(cfg.robot)
    robot.connect()
    names, fps = info["action_names"], info["fps"]
    try:
        start = time.perf_counter()
        while time.perf_counter() - start < cfg.duration_s:
            actions, reply = client.act(robot.get_observation())
            log.info(f"chunk {client.step}: round_trip={reply['round_trip_s']:.3f}s infer={reply['infer_s']:.3f}s")
            for action in actions:
                tick = time.perf_counter()
                robot.send_action({n: float(v) for n, v in zip(names, action, strict=True)})
                precise_sleep(max(0.0, 1 / fps - (time.perf_counter() - tick)))
    finally:
        robot.disconnect()


def run_dry(cfg: ClientConfig, client: PolicyClient, info: dict[str, Any]) -> None:
    """Replay a recorded episode's observations every ``stride`` frames; compare to recorded actions."""
    from lerobot.datasets import LeRobotDataset

    if cfg.dataset_repo_id is None:
        raise ValueError("--dry_run_episode needs --dataset_repo_id (the dataset on this computer)")
    stride, fps = info["stride"], info["fps"]
    # One read per chunk: the observation at frame f plus the recorded actions [f, f + stride).
    ds = LeRobotDataset(cfg.dataset_repo_id, root=cfg.dataset_root,
                        delta_timestamps={"action": [i / fps for i in range(stride)]})
    ep = ds.meta.episodes[cfg.dry_run_episode]
    start, length = int(ep["dataset_from_index"]), int(ep["length"])
    state_names = info["state_names"]
    errors = []
    for f in range(0, length, stride):
        item = ds[start + f]
        obs: dict[str, Any] = dict(zip(state_names, item["observation.state"].tolist(), strict=True))
        for cam in info["cameras"]:
            img = item[f"observation.images.{cam}"]  # (C, H, W) float in [0, 1]
            obs[cam] = (img.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        actions, reply = client.act(obs)
        valid = ~item["action_is_pad"].numpy()
        recorded = item["action"].numpy()
        err = float(np.abs(actions[valid] - recorded[valid]).mean()) if valid.any() else float("nan")
        errors.append(err)
        log.info(f"frame {f:4d}: |pred - recorded| = {err:.3f}  round_trip={reply['round_trip_s']:.3f}s "
                 f"infer={reply['infer_s']:.3f}s")
    log.info(f"dry run done: mean |pred - recorded| action error = {np.nanmean(errors):.3f} over {len(errors)} chunks")


@parser.wrap()
def main(cfg: ClientConfig) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    if (cfg.robot is None) == (cfg.dry_run_episode is None):
        raise ValueError("pass --robot.* for a real robot, or --dry_run_episode for a dry run (not both)")
    client = PolicyClient(cfg.server, cfg.image_encoding)
    try:
        info = client.reset(
            demo_episode=cfg.demo_episode, pick_order=cfg.pick_order, task=cfg.task,
            robot_type=cfg.robot.type if cfg.robot is not None else "",
        )
        log.info(f"server ready: policy={info['policy']} stride={info['stride']} fps={info['fps']} "
                 f"demo={info['demo_episode']} ({info['demo_pick_order']}) task={info['task']!r}")
        (run_robot if cfg.robot is not None else run_dry)(cfg, client, info)
    finally:
        client.close()


if __name__ == "__main__":
    main()

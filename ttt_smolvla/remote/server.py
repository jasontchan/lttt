"""GPU-side policy server: vanilla SmolVLA or SmolVLA+TTT, driven by one robot client at a time.

Control is synchronous and identical for both policies so they compare fairly: the client sends an
observation, the server returns the next ``stride`` actions (50 by default = SmolVLA n_action_steps),
the client executes them and sends the next observation. For TTT this is exactly one memory step per
chunk, as in training.

    # TTT checkpoint (from `python -m ttt_smolvla.train`)
    uv run python -m ttt_smolvla.remote.server --policy=ttt \
        --checkpoint=outputs/train/smolvla_ttt_triblock/checkpoints/last \
        --dataset_repo_id=jasontchan/lttt-triblock-pp_20261207_173144

    # vanilla SmolVLA (lerobot-train output dir `.../checkpoints/last/pretrained_model`, or a Hub repo)
    uv run python -m ttt_smolvla.remote.server --policy=vanilla \
        --checkpoint=jasontchan/smolvla_triblock \
        --dataset_repo_id=jasontchan/lttt-triblock-pp_20261207_173144

Listens on 127.0.0.1 by default: reach it from the robot computer through an SSH tunnel.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import socket
import time
from typing import Any

import numpy as np
import torch

from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.episode_annotations import episodes_by_pick_order, normalize_pick_order
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.policies.utils import build_inference_frame

from ..common import DEFAULT_RENAME_MAP, load_policy
from ..infer import TTTPolicyRunner
from .protocol import recv_message, send_message

log = logging.getLogger("ttt_smolvla.server")


class Backend:
    kind: str
    stride: int

    def reset(self, demo_episode: int | None) -> None: ...

    def act(self, frame: dict[str, Any]) -> np.ndarray: ...


class VanillaBackend(Backend):
    kind = "vanilla"

    def __init__(self, checkpoint: str, ds_meta, rename_map: dict[str, str], device: str):
        self.policy, self.preprocessor, self.postprocessor = load_policy(
            checkpoint, ds_meta, rename_map, device, dataset_stats_for_processors=False
        )
        self.policy.eval()
        self.stride = self.policy.config.n_action_steps

    def reset(self, demo_episode: int | None) -> None:
        self.policy.reset()  # the demo is not used: vanilla SmolVLA has no memory

    @torch.no_grad()
    def act(self, frame: dict[str, Any]) -> np.ndarray:
        chunk = self.policy.predict_action_chunk(self.preprocessor(frame))
        return self.postprocessor(chunk)[0, : self.stride].float().cpu().numpy()


class TTTBackend(Backend):
    kind = "ttt"

    def __init__(self, checkpoint: str, ds_meta, dataset_repo_id: str, dataset_root: str | None, device: str):
        self.runner = TTTPolicyRunner(checkpoint, ds_meta, device)
        self.stride = self.runner.cfg.stride
        self.dataset = LeRobotDataset(
            dataset_repo_id, root=dataset_root,
            delta_timestamps=resolve_delta_timestamps(self.runner.policy.config, ds_meta, self.runner.rename_map),
        )

    def reset(self, demo_episode: int | None) -> None:
        self.runner.reset()
        if demo_episode is not None:
            t0 = time.perf_counter()
            self.runner.encode_demo(self.dataset, demo_episode)
            log.info(f"encoded demo episode {demo_episode} in {time.perf_counter() - t0:.2f}s")
        else:
            log.warning("no demo given: TTT policy starts from empty memory")

    def act(self, frame: dict[str, Any]) -> np.ndarray:
        return self.runner.act(frame)[: self.stride].float().cpu().numpy()


class PolicyServer:
    def __init__(self, backend: Backend, ds_meta: LeRobotDatasetMetadata, device: str):
        self.backend = backend
        self.ds_meta = ds_meta
        self.device = torch.device(device)
        feats = ds_meta.features
        self.action_names: list[str] = list(feats["action"]["names"])
        self.state_names: list[str] = list(feats["observation.state"]["names"])
        self.cameras = {
            key.removeprefix("observation.images."): tuple(ft["shape"])
            for key, ft in feats.items() if key.startswith("observation.images.")
        }
        self.task: str | None = None
        self.robot_type = ""

    # --- session ---------------------------------------------------------------------------------

    def handle_reset(self, header: dict[str, Any]) -> dict[str, Any]:
        demo, order = header.get("demo_episode"), header.get("pick_order")
        if demo is not None and order is not None:
            raise ValueError("pass demo_episode or pick_order, not both")
        if order is not None:
            order = normalize_pick_order(order)
            candidates = episodes_by_pick_order(self.ds_meta)[order]
            if not candidates:
                raise ValueError(f"no episode with pick order {order}")
            demo = random.choice(candidates)
        if demo is not None and not 0 <= int(demo) < self.ds_meta.total_episodes:
            raise ValueError(f"demo_episode {demo} out of range (0..{self.ds_meta.total_episodes - 1})")
        demo = None if demo is None else int(demo)
        demo_row = self.ds_meta.episodes[demo] if demo is not None else None

        # Instruction: explicit > the demo's own task (spells out the order for a speclang dataset)
        # > the dataset's only task.
        task = header.get("task") or (demo_row["tasks"][0] if demo_row is not None else None)
        if task is None:
            tasks = list(self.ds_meta.tasks.index)
            if len(tasks) != 1:
                raise ValueError(f"dataset has {len(tasks)} tasks; pass task, demo_episode or pick_order")
            task = tasks[0]
        self.task = task
        self.robot_type = header.get("robot_type", "")
        self.backend.reset(demo)
        info = {
            "type": "ready", "policy": self.backend.kind, "stride": self.backend.stride,
            "fps": self.ds_meta.fps, "action_names": self.action_names, "task": task,
            "demo_episode": demo, "demo_pick_order": demo_row.get("pick_order") if demo_row else None,
            "cameras": {k: list(v) for k, v in self.cameras.items()}, "state_names": self.state_names,
        }
        log.info(f"session reset: {json.dumps({k: v for k, v in info.items() if k != 'action_names'})}")
        return info

    def check_observation(self, scalars: dict[str, float], images: dict[str, np.ndarray]) -> None:
        missing = [n for n in self.state_names if n not in scalars]
        missing += [c for c in self.cameras if c not in images]
        if missing:
            raise ValueError(f"observation is missing {missing}")
        for cam, shape in self.cameras.items():
            if tuple(images[cam].shape) != shape:
                raise ValueError(f"camera {cam!r} sent shape {images[cam].shape}, training used {shape}")

    def handle_act(self, header: dict[str, Any], arrays: dict[str, np.ndarray]) -> tuple[dict, dict]:
        if self.task is None:
            raise ValueError("send a reset message before act")
        scalars = header.get("scalars", {})
        self.check_observation(scalars, arrays)
        t0 = time.perf_counter()
        frame = build_inference_frame({**scalars, **arrays}, self.device, self.ds_meta.features, self.task,
                                      self.robot_type)
        actions = self.backend.act(frame).astype(np.float32)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return {"type": "actions", "infer_s": time.perf_counter() - t0, "step": header.get("step")}, {
            "actions": actions
        }

    # --- networking ------------------------------------------------------------------------------

    def serve(self, host: str, port: int) -> None:
        with socket.create_server((host, port)) as srv:
            log.info(f"policy server ({self.backend.kind}) listening on {host}:{port}")
            while True:
                conn, addr = srv.accept()
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                log.info(f"client connected from {addr}")
                with conn:
                    self._serve_connection(conn)
                self.task = None
                log.info("client disconnected; waiting for the next one")

    def _serve_connection(self, conn: socket.socket) -> None:
        while True:
            try:
                header, arrays = recv_message(conn)
            except (ConnectionError, OSError):
                return
            kind = header.get("type")
            try:
                if kind == "reset":
                    send_message(conn, self.handle_reset(header))
                elif kind == "act":
                    reply, reply_arrays = self.handle_act(header, arrays)
                    send_message(conn, reply, reply_arrays)
                elif kind == "bye":
                    return
                else:
                    raise ValueError(f"unknown message type {kind!r}")
            except Exception as e:  # report to the client instead of dropping the connection
                log.exception(f"error handling {kind!r}")
                send_message(conn, {"type": "error", "message": f"{type(e).__name__}: {e}"})


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", choices=["ttt", "vanilla"], required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset_repo_id", required=True,
                   help="Dataset the policy was trained on: features, stats, tasks and demo episodes.")
    p.add_argument("--dataset_root", default=None)
    p.add_argument("--rename_map", default=json.dumps(DEFAULT_RENAME_MAP), help="vanilla only")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)

    ds_meta = LeRobotDatasetMetadata(args.dataset_repo_id, root=args.dataset_root)
    if args.policy == "ttt":
        backend: Backend = TTTBackend(args.checkpoint, ds_meta, args.dataset_repo_id, args.dataset_root, args.device)
    else:
        backend = VanillaBackend(args.checkpoint, ds_meta, json.loads(args.rename_map), args.device)
    PolicyServer(backend, ds_meta, args.device).serve(args.host, args.port)


if __name__ == "__main__":
    main()

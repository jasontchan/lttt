#!/usr/bin/env python

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import io
import sys

import pytest
import torch

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.episode_annotations import (
    PICK_ORDER_KEY,
    VALID_PICK_ORDERS,
    episodes_by_pick_order,
    get_episode_annotations,
    normalize_pick_order,
    pick_order_from_digit,
    set_episode_annotation,
    validate_extra_episode_metadata,
)
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from tests.fixtures.constants import DEFAULT_FPS, DUMMY_REPO_ID

FEATURES = {
    "state": {"dtype": "float32", "shape": (6,), "names": None},
    "action": {"dtype": "float32", "shape": (6,), "names": None},
}
TASK = "pick up the cubes and place them in the bin"


def _record(root, orders, frames_per_episode=4):
    dataset = LeRobotDataset.create(repo_id=DUMMY_REPO_ID, fps=DEFAULT_FPS, features=FEATURES, root=root)
    for order in orders:
        for _ in range(frames_per_episode):
            dataset.add_frame({"task": TASK, "state": torch.randn(6), "action": torch.randn(6)})
        extra = None if order is None else {PICK_ORDER_KEY: order}
        dataset.save_episode(extra_episode_metadata=extra)
    dataset.finalize()
    return dataset


def test_pick_order_helpers():
    assert len(VALID_PICK_ORDERS) == 6 and len(set(VALID_PICK_ORDERS)) == 6
    assert normalize_pick_order("r, g y") == "RGY"
    with pytest.raises(ValueError):
        normalize_pick_order("RRG")
    assert [pick_order_from_digit(str(i)) for i in range(1, 7)] == list(VALID_PICK_ORDERS)
    assert pick_order_from_digit("0") is None
    assert pick_order_from_digit("7") is None
    assert pick_order_from_digit("r") is None


@pytest.mark.parametrize(
    "extra", [{"episode_index": 1}, {"data/chunk_index": 0}, {"stats/x": 1}, {"pick_order": ["R"]}]
)
def test_validate_rejects_reserved_or_nonscalar(extra):
    with pytest.raises((ValueError, TypeError)):
        validate_extra_episode_metadata(extra)


def test_pick_order_roundtrip_and_not_a_frame_feature(tmp_path):
    orders = ["RGY", "GYR", "RGY", "YGR"]
    _record(tmp_path / "ds", orders)

    meta = LeRobotDatasetMetadata(DUMMY_REPO_ID, root=tmp_path / "ds")
    assert get_episode_annotations(meta) == dict(enumerate(orders))
    groups = episodes_by_pick_order(meta)
    assert groups["RGY"] == [0, 2] and groups["GYR"] == [1] and groups["RYG"] == []

    # Training-side: the annotation selects episodes but never shows up in samples.
    ds = LeRobotDataset(DUMMY_REPO_ID, root=tmp_path / "ds", episodes=groups["RGY"])
    assert ds.num_episodes == 2
    item = ds[0]
    assert PICK_ORDER_KEY not in item
    assert PICK_ORDER_KEY not in ds.features


def test_dataset_without_annotation_unchanged(tmp_path):
    _record(tmp_path / "ds", [None, None])
    meta = LeRobotDatasetMetadata(DUMMY_REPO_ID, root=tmp_path / "ds")
    assert PICK_ORDER_KEY not in meta.episodes.column_names
    with pytest.raises(KeyError):
        get_episode_annotations(meta)


def test_set_episode_annotation_fixes_label(tmp_path):
    _record(tmp_path / "ds", ["RGY", "RGY", "RGY"])
    set_episode_annotation(tmp_path / "ds", 1, PICK_ORDER_KEY, "YRG")
    meta = LeRobotDatasetMetadata(DUMMY_REPO_ID, root=tmp_path / "ds")
    assert get_episode_annotations(meta) == {0: "RGY", 1: "YRG", 2: "RGY"}
    # The dataset still loads normally after the edit.
    assert len(LeRobotDataset(DUMMY_REPO_ID, root=tmp_path / "ds")) == 12


def test_resume_appends_annotation(tmp_path):
    _record(tmp_path / "ds", ["RGY", "GRY"])
    dataset = LeRobotDataset.resume(DUMMY_REPO_ID, root=tmp_path / "ds")
    for _ in range(4):
        dataset.add_frame({"task": TASK, "state": torch.randn(6), "action": torch.randn(6)})
    dataset.save_episode(extra_episode_metadata={PICK_ORDER_KEY: "YGR"})
    dataset.finalize()
    meta = LeRobotDatasetMetadata(DUMMY_REPO_ID, root=tmp_path / "ds")
    assert get_episode_annotations(meta) == {0: "RGY", 1: "GRY", 2: "YGR"}


def test_keyboard_listener_forwards_non_control_keys(monkeypatch):
    from lerobot.utils import keyboard_input as ki

    monkeypatch.setattr(ki, "pynput_can_capture", lambda: False)
    stdin = io.StringIO("")
    stdin.isatty = lambda: True
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(ki.TerminalKeyListener, "start", lambda self: None)
    seen = []
    listener, events = ki.init_keyboard_listener(on_other_key=seen.append)
    listener._on_key("3")
    listener._on_key("r")  # control key: not forwarded
    assert seen == ["3"]
    assert events["rerecord_episode"] is True

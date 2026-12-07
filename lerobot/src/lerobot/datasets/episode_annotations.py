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

"""Per-episode annotations stored as extra columns of ``meta/episodes/*.parquet``.

Annotations are episode-level metadata (one scalar per episode), *not* frame features:
they never appear in ``LeRobotDataset.__getitem__`` and never condition the policy.
They are meant for training-time decisions such as which episodes to sample.

The pick-and-place project uses a single annotation, ``pick_order``: the order in which the
red (R), green (G) and yellow (Y) cubes were placed in the bin, e.g. ``"RGY"``.

Reading at training time::

    from lerobot.datasets import LeRobotDatasetMetadata
    from lerobot.datasets.episode_annotations import episodes_by_pick_order

    meta = LeRobotDatasetMetadata(repo_id, root=root)
    groups = episodes_by_pick_order(meta)  # {"RGY": [0, 4, ...], "GYR": [...], ...}
    dataset = LeRobotDataset(repo_id, root=root, episodes=groups["RGY"] + groups["GYR"])

Fixing a mislabeled episode after recording (dataset must not be open for writing)::

    python -m lerobot.datasets.episode_annotations show --root <dataset_root>
    python -m lerobot.datasets.episode_annotations set --root <dataset_root> --episode 3 --value RGY
"""

from __future__ import annotations

import argparse
import itertools
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

PICK_ORDER_KEY = "pick_order"
CUBE_COLORS = ("R", "G", "Y")
# Fixed, documented ordering: the digit shown in `lerobot-record` is the 1-based index here.
VALID_PICK_ORDERS: tuple[str, ...] = tuple("".join(p) for p in itertools.permutations(CUBE_COLORS))
# -> ("RGY", "RYG", "GRY", "GYR", "YRG", "YGR")

# Columns LeRobot itself writes to meta/episodes. Prefixed columns ("data/", "videos/", "meta/",
# "stats/") are rejected wholesale by the "/" check below.
_RESERVED_EPISODE_KEYS = frozenset(
    {"episode_index", "tasks", "length", "dataset_from_index", "dataset_to_index"}
)


def validate_extra_episode_metadata(extra: dict[str, Any] | None) -> None:
    """Reject annotation keys that would clobber LeRobot's own episode columns, and non-scalar values."""
    if not extra:
        return
    for key, value in extra.items():
        if not isinstance(key, str) or not key or "/" in key or key in _RESERVED_EPISODE_KEYS:
            raise ValueError(
                f"Invalid episode annotation key {key!r}: it must be a non-empty string without '/' "
                f"and not one of {sorted(_RESERVED_EPISODE_KEYS)}."
            )
        if not isinstance(value, (str, int, float, bool)):
            raise TypeError(
                f"Episode annotation {key!r} must be a str/int/float/bool scalar, got {type(value).__name__}."
            )


def normalize_pick_order(value: str) -> str:
    """Normalize user input like ``"r g y"``, ``"R,G,Y"`` or ``"rgy"`` to ``"RGY"`` and validate it."""
    order = "".join(ch for ch in value.upper() if ch.isalpha())
    if order not in VALID_PICK_ORDERS:
        raise ValueError(f"Invalid pick order {value!r}; expected one of {list(VALID_PICK_ORDERS)}.")
    return order


def pick_order_menu() -> str:
    """One-line menu mapping digit keys to pick orders, e.g. ``1=RGY  2=RYG  ...``."""
    return "  ".join(f"{i}={order}" for i, order in enumerate(VALID_PICK_ORDERS, start=1))


def pick_order_from_digit(key: str) -> str | None:
    """Map a digit key (``"1"``..``"6"``) to its pick order, or ``None`` for any other key."""
    if len(key) == 1 and key.isdigit() and 1 <= int(key) <= len(VALID_PICK_ORDERS):
        return VALID_PICK_ORDERS[int(key) - 1]
    return None


def episode_annotation_keys(meta) -> set[str]:
    """Annotation columns present in ``meta.episodes`` (empty set for a dataset with no episodes)."""
    if meta.episodes is None or len(meta.episodes) == 0:
        return set()
    return {
        name for name in meta.episodes.column_names if "/" not in name and name not in _RESERVED_EPISODE_KEYS
    }


def get_episode_annotations(meta, key: str = PICK_ORDER_KEY) -> dict[int, Any]:
    """Return ``{episode_index: value}`` for annotation ``key`` from a ``LeRobotDatasetMetadata``."""
    if meta.episodes is None or len(meta.episodes) == 0:
        return {}
    if key not in meta.episodes.column_names:
        raise KeyError(
            f"Dataset {meta.repo_id!r} has no episode annotation {key!r}. "
            f"Available annotations: {sorted(episode_annotation_keys(meta))}"
        )
    return dict(zip(meta.episodes["episode_index"], meta.episodes[key], strict=True))


def episodes_by_annotation(meta, key: str = PICK_ORDER_KEY) -> dict[Any, list[int]]:
    """Group episode indices by the value of annotation ``key``."""
    groups: dict[Any, list[int]] = defaultdict(list)
    for ep_idx, value in get_episode_annotations(meta, key).items():
        groups[value].append(ep_idx)
    return dict(groups)


def episodes_by_pick_order(meta) -> dict[str, list[int]]:
    """``{"RGY": [episode indices...], ...}``; orders with no episodes are present with an empty list."""
    groups = episodes_by_annotation(meta, PICK_ORDER_KEY)
    return {order: groups.get(order, []) for order in VALID_PICK_ORDERS}


def set_episode_annotation(root: str | Path, episode_index: int, key: str, value: Any) -> None:
    """Overwrite one episode's annotation in place on disk.

    Only use on a dataset that is not currently being recorded to. The column must already exist
    (i.e. the dataset was recorded with this annotation); every row keeps the same schema.
    """
    validate_extra_episode_metadata({key: value})
    paths = sorted((Path(root) / "meta" / "episodes").glob("*/*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No episode metadata found under {Path(root) / 'meta' / 'episodes'}")
    for path in paths:
        table = pq.read_table(path)
        ep_col = table.column("episode_index").to_pylist()
        if episode_index not in ep_col:
            continue
        if key not in table.column_names:
            raise KeyError(
                f"{path} has no {key!r} column; this dataset was not recorded with that annotation."
            )
        col_idx = table.column_names.index(key)
        field = table.schema.field(key)
        values = table.column(key).to_pylist()
        values[ep_col.index(episode_index)] = value
        table = table.set_column(col_idx, field, pa.array(values, type=field.type))
        pq.write_table(table, path, compression="snappy")
        return
    raise IndexError(f"Episode {episode_index} not found in {Path(root)}")


def _read_annotations_from_disk(root: Path, key: str) -> dict[int, Any]:
    out: dict[int, Any] = {}
    for path in sorted((root / "meta" / "episodes").glob("*/*.parquet")):
        table = pq.read_table(path, columns=None)
        if key not in table.column_names:
            raise KeyError(f"{path} has no {key!r} column.")
        out.update(zip(table.column("episode_index").to_pylist(), table.column(key).to_pylist(), strict=True))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect or fix per-episode annotations of a local dataset.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    show = sub.add_parser("show", help="Print every episode's annotation and per-value counts.")
    show.add_argument("--root", type=Path, required=True)
    show.add_argument("--key", default=PICK_ORDER_KEY)
    setp = sub.add_parser("set", help="Overwrite one episode's annotation.")
    setp.add_argument("--root", type=Path, required=True)
    setp.add_argument("--key", default=PICK_ORDER_KEY)
    setp.add_argument("--episode", type=int, required=True)
    setp.add_argument("--value", required=True)
    args = parser.parse_args()

    if args.cmd == "set":
        value = normalize_pick_order(args.value) if args.key == PICK_ORDER_KEY else args.value
        set_episode_annotation(args.root, args.episode, args.key, value)
        print(f"episode {args.episode}: {args.key} = {value}")
        return

    annotations = _read_annotations_from_disk(args.root, args.key)
    for ep_idx in sorted(annotations):
        print(f"episode {ep_idx:4d}: {annotations[ep_idx]}")
    counts: dict[Any, int] = defaultdict(int)
    for value in annotations.values():
        counts[value] += 1
    print("counts:", dict(sorted(counts.items(), key=lambda kv: str(kv[0]))))


if __name__ == "__main__":
    main()

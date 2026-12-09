"""Wire format between the robot client and the GPU policy server.

One message = 8-byte big-endian header length, a UTF-8 JSON header, then the raw bytes of each array
listed in ``header["arrays"]`` back to back. No pickle: the server never executes received data.

Images can be PNG (lossless, default) or JPEG encoded to save bandwidth on slow links.
"""

from __future__ import annotations

import json
import socket
import struct
from typing import Any

import cv2
import numpy as np

PROTOCOL_VERSION = 1
_LEN = struct.Struct(">Q")
MAX_HEADER_BYTES = 1 << 20
MAX_PAYLOAD_BYTES = 256 << 20


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("peer closed the connection")
        got += k
    return bytes(buf)


def encode_array(arr: np.ndarray, encoding: str) -> tuple[dict[str, Any], bytes]:
    if encoding == "raw" or arr.ndim != 3 or arr.dtype != np.uint8:
        arr = np.ascontiguousarray(arr)
        return {"dtype": arr.dtype.str, "shape": list(arr.shape), "encoding": "raw"}, arr.tobytes()
    # Robot cameras give RGB; OpenCV codecs expect BGR. Round-trips exactly for PNG.
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    if encoding == "png":
        ok, data = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    elif encoding == "jpeg":
        ok, data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    else:
        raise ValueError(f"unknown image encoding {encoding!r}")
    if not ok:
        raise RuntimeError(f"failed to {encoding}-encode an image of shape {arr.shape}")
    return {"dtype": "|u1", "shape": list(arr.shape), "encoding": encoding}, data.tobytes()


def decode_array(meta: dict[str, Any], data: bytes) -> np.ndarray:
    if meta["encoding"] == "raw":
        return np.frombuffer(data, dtype=np.dtype(meta["dtype"])).reshape(meta["shape"]).copy()
    bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None or list(bgr.shape) != list(meta["shape"]):
        raise ValueError(f"bad {meta['encoding']} image payload")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def send_message(
    sock: socket.socket, header: dict[str, Any], arrays: dict[str, np.ndarray] | None = None,
    image_encoding: str = "raw",
) -> int:
    """Send a message; returns the number of bytes written."""
    metas, blobs = [], []
    for name, arr in (arrays or {}).items():
        meta, blob = encode_array(np.asarray(arr), image_encoding)
        meta.update(name=name, nbytes=len(blob))
        metas.append(meta)
        blobs.append(blob)
    head = json.dumps({**header, "v": PROTOCOL_VERSION, "arrays": metas}).encode()
    payload = b"".join([_LEN.pack(len(head)), head, *blobs])
    sock.sendall(payload)
    return len(payload)


def recv_message(sock: socket.socket) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    (head_len,) = _LEN.unpack(_recv_exact(sock, _LEN.size))
    if head_len > MAX_HEADER_BYTES:
        raise ValueError(f"header too large ({head_len} bytes)")
    header = json.loads(_recv_exact(sock, head_len))
    if header.get("v") != PROTOCOL_VERSION:
        raise ValueError(f"protocol version mismatch: got {header.get('v')}, expected {PROTOCOL_VERSION}")
    metas = header.pop("arrays", [])
    if sum(int(m["nbytes"]) for m in metas) > MAX_PAYLOAD_BYTES:
        raise ValueError("payload too large")
    arrays = {m["name"]: decode_array(m, _recv_exact(sock, int(m["nbytes"]))) for m in metas}
    return header, arrays


def split_observation(obs: dict[str, Any]) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Split a robot observation into scalar readings and array (camera) readings."""
    scalars, arrays = {}, {}
    for key, value in obs.items():
        if isinstance(value, np.ndarray) and value.ndim >= 1:
            arrays[key] = value
        else:
            scalars[key] = float(value)
    return scalars, arrays

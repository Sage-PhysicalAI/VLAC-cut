"""Wire encoding for the ARX ZMQ request/response protocol."""

from __future__ import annotations

import pickle
from typing import Any, Mapping

import msgpack
import numpy as np


RPC_CODECS = ("pickle", "msgpack")
# VLARLKit's established real-robot client uses Python pickle. Keep that wire
# format as the default so the open-source branches preserve the tested setup.
DEFAULT_RPC_CODEC = "pickle"
MAX_RPC_MESSAGE_BYTES = 64 * 1024 * 1024
MAX_RPC_ARRAY_ELEMENTS = 32 * 1024 * 1024
MAX_RPC_ARRAY_DIMENSIONS = 8
_NDARRAY_MARKER = "__arx_ndarray__"


def _to_wire(value: Any, *, depth: int = 0) -> Any:
    if depth > 32:
        raise ValueError("RPC value nesting exceeds 32 levels")
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject or value.dtype.kind not in "buif":
            raise TypeError(f"Unsupported ndarray dtype: {value.dtype}")
        contiguous = np.ascontiguousarray(value)
        if contiguous.size > MAX_RPC_ARRAY_ELEMENTS:
            raise ValueError(
                f"RPC ndarray has {contiguous.size} elements; "
                f"maximum is {MAX_RPC_ARRAY_ELEMENTS}"
            )
        return {
            _NDARRAY_MARKER: True,
            "dtype": contiguous.dtype.str,
            "shape": list(contiguous.shape),
            "data": contiguous.tobytes(),
        }
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        encoded = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"RPC mapping keys must be strings, got {type(key).__name__}")
            encoded[key] = _to_wire(item, depth=depth + 1)
        return encoded
    if isinstance(value, (list, tuple)):
        return [_to_wire(item, depth=depth + 1) for item in value]
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    raise TypeError(f"Unsupported RPC value type: {type(value).__name__}")


def _from_wire(value: Any, *, depth: int = 0) -> Any:
    if depth > 32:
        raise ValueError("RPC value nesting exceeds 32 levels")
    if isinstance(value, dict):
        if value.get(_NDARRAY_MARKER) is True:
            if set(value) != {_NDARRAY_MARKER, "dtype", "shape", "data"}:
                raise ValueError("Malformed RPC ndarray fields")
            try:
                dtype = np.dtype(value["dtype"])
            except (TypeError, ValueError) as exc:
                raise ValueError("Malformed RPC ndarray dtype") from exc
            if dtype.hasobject or dtype.kind not in "buif" or dtype.itemsize > 8:
                raise ValueError(f"Unsupported RPC ndarray dtype: {dtype}")
            shape = value["shape"]
            data = value["data"]
            if (
                not isinstance(shape, list)
                or len(shape) > MAX_RPC_ARRAY_DIMENSIONS
                or any(
                    not isinstance(size, int)
                    or isinstance(size, bool)
                    or size < 0
                    or size > MAX_RPC_ARRAY_ELEMENTS
                    for size in shape
                )
                or not isinstance(data, bytes)
            ):
                raise ValueError("Malformed RPC ndarray metadata")
            element_count = 1
            for size in shape:
                element_count *= size
                if element_count > MAX_RPC_ARRAY_ELEMENTS:
                    raise ValueError(
                        f"RPC ndarray exceeds {MAX_RPC_ARRAY_ELEMENTS} elements"
                    )
            expected_bytes = element_count * dtype.itemsize
            if len(data) != expected_bytes:
                raise ValueError(
                    f"RPC ndarray byte length mismatch: expected {expected_bytes}, got {len(data)}"
                )
            return np.frombuffer(data, dtype=dtype).reshape(shape).copy()
        if any(not isinstance(key, str) for key in value):
            raise ValueError("RPC mapping keys must be strings")
        return {key: _from_wire(item, depth=depth + 1) for key, item in value.items()}
    if isinstance(value, list):
        return [_from_wire(item, depth=depth + 1) for item in value]
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    raise ValueError(f"Unsupported decoded RPC value type: {type(value).__name__}")


def encode_message(
    value: Any,
    *,
    codec: str = DEFAULT_RPC_CODEC,
) -> bytes:
    """Encode one RPC value using the selected wire format."""
    if codec == "pickle":
        return pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    if codec != "msgpack":
        raise ValueError(f"Unsupported RPC codec: {codec}")
    payload = msgpack.packb(_to_wire(value), use_bin_type=True)
    if len(payload) > MAX_RPC_MESSAGE_BYTES:
        raise ValueError(
            f"Encoded RPC message is {len(payload)} bytes; maximum is {MAX_RPC_MESSAGE_BYTES}"
        )
    return payload


def decode_message(
    payload: bytes,
    *,
    codec: str = DEFAULT_RPC_CODEC,
    max_message_bytes: int = MAX_RPC_MESSAGE_BYTES,
) -> Any:
    """Decode one bounded RPC value using the selected wire format."""
    max_message_bytes = int(max_message_bytes)
    if max_message_bytes <= 0:
        raise ValueError("max_message_bytes must be positive")
    if len(payload) > max_message_bytes:
        raise ValueError(
            f"RPC message is {len(payload)} bytes; maximum is {max_message_bytes}"
        )
    if codec == "pickle":
        return pickle.loads(payload)
    if codec != "msgpack":
        raise ValueError(f"Unsupported RPC codec: {codec}")
    unpacked = msgpack.unpackb(
        payload,
        raw=False,
        strict_map_key=True,
        max_str_len=max_message_bytes,
        max_bin_len=max_message_bytes,
        max_array_len=MAX_RPC_ARRAY_ELEMENTS,
        max_map_len=MAX_RPC_ARRAY_ELEMENTS,
        max_ext_len=0,
    )
    return _from_wire(unpacked)

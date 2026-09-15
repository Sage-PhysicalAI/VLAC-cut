#!/usr/bin/env python3
"""Minimal ZMQ REQ client for the ARX single-arm robot service protocol.

Examples:
  # Syntax / import check only (no sockets):
  python3 examples/minimal_req_client.py --dry-run-check

  # Against a running dry-run or hardware service:
  python3 examples/minimal_req_client.py --host 127.0.0.1 --port 7000 --health
  python3 examples/minimal_req_client.py --host 127.0.0.1 --port 7000 --smoke
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import zmq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rpc_codec import DEFAULT_RPC_CODEC, RPC_CODECS, decode_message, encode_message


def call(
    sock: zmq.Socket,
    method: str,
    *,
    codec: str,
    **kwargs: Any,
) -> Any:
    sock.send(
        encode_message(
            {"method": method, "kwargs": kwargs},
            codec=codec,
        )
    )
    reply = decode_message(
        sock.recv(),
        codec=codec,
    )
    if not reply.get("ok", False):
        raise RuntimeError(reply.get("error", "unknown error"))
    return reply["result"]


def build_socket(host: str, port: int, timeout_ms: int) -> zmq.Socket:
    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.REQ)
    sock.setsockopt(zmq.LINGER, 0)
    sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
    sock.setsockopt(zmq.SNDTIMEO, timeout_ms)
    sock.connect(f"tcp://{host}:{port}")
    return sock


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7000)
    parser.add_argument("--timeout-ms", type=int, default=5000)
    parser.add_argument("--rpc-codec", choices=RPC_CODECS, default=DEFAULT_RPC_CODEC)
    parser.add_argument("--dry-run-check", action="store_true", help="Validate imports and exit")
    parser.add_argument("--health", action="store_true", help="Call health() and print result")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="health → reset → one zero chunk_step (requires interactive confirm if enabled)",
    )
    parser.add_argument("--chunk-size", type=int, default=4)
    args = parser.parse_args()

    if args.dry_run_check:
        _ = (np, zmq, encode_message, decode_message)
        print("minimal_req_client: imports ok")
        return 0

    if not args.health and not args.smoke:
        parser.error("pass --dry-run-check, --health, and/or --smoke")

    sock = build_socket(args.host, args.port, args.timeout_ms)
    try:
        if args.health or args.smoke:
            health = call(
                sock,
                "health",
                codec=args.rpc_codec,
            )
            print("health:", health)
        if args.smoke:
            obs = call(
                sock,
                "reset",
                codec=args.rpc_codec,
            )
            print("reset keys:", sorted(obs.keys()) if isinstance(obs, dict) else type(obs))
            chunk = np.zeros((args.chunk_size, 7), dtype=np.float32)
            result = call(
                sock,
                "chunk_step",
                codec=args.rpc_codec,
                action_chunk=chunk,
            )
            print("chunk_step keys:", sorted(result.keys()) if isinstance(result, dict) else type(result))
            print("executed_count:", result.get("executed_count"))
    except zmq.Again:
        print(f"timeout talking to tcp://{args.host}:{args.port}", file=sys.stderr)
        return 1
    finally:
        sock.close(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Start a dry-run robot service and send a short random action chunk.

No hardware motion: uses --dry-run on the service process.

  python3 examples/random_policy_dry_run.py
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import zmq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rpc_codec import decode_message, encode_message

PORT = 17999
ROBOT_ID = "arx_dry_run_demo"


def call(sock: zmq.Socket, method: str, **kwargs):
    sock.send(encode_message({"method": method, "kwargs": kwargs}))
    reply = decode_message(sock.recv())
    if not reply.get("ok", False):
        raise RuntimeError(reply.get("error", "unknown error"))
    return reply["result"]


def main() -> int:
    cmd = [
        sys.executable,
        str(ROOT / "vlac_arx_singlearm_robot_service.py"),
        "--dry-run",
        "--robot-id",
        ROBOT_ID,
        "--bind-host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--instruction-http-port",
        "0",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    sock = None
    try:
        deadline = time.time() + 20.0
        last_err = None
        while time.time() < deadline:
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                print(out, file=sys.stderr)
                print("service exited early", file=sys.stderr)
                return 1
            ctx = zmq.Context.instance()
            sock = ctx.socket(zmq.REQ)
            sock.setsockopt(zmq.LINGER, 0)
            sock.setsockopt(zmq.RCVTIMEO, 1000)
            sock.setsockopt(zmq.SNDTIMEO, 1000)
            sock.connect(f"tcp://127.0.0.1:{PORT}")
            try:
                health = call(sock, "health")
                print("health:", health)
                break
            except Exception as exc:  # noqa: BLE001 — retry until ready
                last_err = exc
                sock.close(0)
                sock = None
                time.sleep(0.25)
        else:
            print(f"service did not become ready: {last_err}", file=sys.stderr)
            return 1

        assert sock is not None
        call(sock, "reset")
        chunk = (np.random.randn(4, 7) * 0.01).astype(np.float32)
        chunk[:, 6] = 0.0
        result = call(sock, "chunk_step", action_chunk=chunk)
        print("executed_count:", result.get("executed_count"))
        print("random_policy_dry_run: ok")
        return 0
    finally:
        if sock is not None:
            sock.close(0)
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())

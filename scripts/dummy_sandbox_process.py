"""Harmless local dummy process for sandbox lifecycle tests."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sandbox-root", required=True)
    parser.add_argument("--token", required=True)
    parser.add_argument("--heartbeat-file", required=True)
    parser.add_argument("--stop-file", required=True)
    parser.add_argument("--max-runtime-seconds", type=float, required=True)
    parser.add_argument("--heartbeat-interval-seconds", type=float, default=0.1)
    args = parser.parse_args()

    if args.max_runtime_seconds <= 0:
        print("max runtime must be positive", file=sys.stderr)
        return 2
    if args.heartbeat_interval_seconds <= 0:
        print("heartbeat interval must be positive", file=sys.stderr)
        return 2

    sandbox_root = Path(args.sandbox_root).resolve(strict=False)
    heartbeat_file = _resolve_inside(sandbox_root, args.heartbeat_file)
    stop_file = _resolve_inside(sandbox_root, args.stop_file)
    heartbeat_file.parent.mkdir(parents=True, exist_ok=True)
    stop_file.parent.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    counter = 0
    print(f"dummy_sandbox_process started token={args.token}", flush=True)
    try:
        while True:
            now = time.monotonic()
            if stop_file.exists():
                print("dummy_sandbox_process stop file observed", flush=True)
                return 0
            if now - started >= args.max_runtime_seconds:
                print("dummy_sandbox_process max runtime elapsed", flush=True)
                return 0
            heartbeat_file.write_text(
                f"token={args.token}\nheartbeat={counter}\n",
                encoding="utf-8",
            )
            counter += 1
            time.sleep(args.heartbeat_interval_seconds)
    except KeyboardInterrupt:
        print("dummy_sandbox_process interrupted", flush=True)
        return 0


def _resolve_inside(sandbox_root: Path, value: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute():
        resolved = candidate.resolve(strict=False)
    else:
        resolved = sandbox_root.joinpath(candidate).resolve(strict=False)
    try:
        resolved.relative_to(sandbox_root)
    except ValueError as exc:
        raise SystemExit(f"path outside sandbox: {value}") from exc
    return resolved


if __name__ == "__main__":
    raise SystemExit(main())

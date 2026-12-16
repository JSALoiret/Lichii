#!/usr/bin/env python3
"""Measure a running game's guest presents against an independent wall clock."""

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from debug_mcp import Emulator  # noqa: E402


def measure(emulator, seconds, refresh_hz):
    def status():
        info = emulator.call("status", {"fps_window_ms": 0}, 5)
        if info["paused"] or not info["powered_on"]:
            raise RuntimeError("game paused or stopped")
        return info

    start = time.monotonic()
    before = status()
    timings = emulator.call("frame_times", {"seconds": seconds, "refresh_hz": refresh_hz},
                            seconds + 10)
    after = status()
    elapsed = time.monotonic() - start
    delta = after["presents"] - before["presents"]
    if (any(before[key] != after[key] for key in ("program_id", "scm_rev", "renderer"))
            or after["uptime_s"] < before["uptime_s"] or delta <= timings["frames"]):
        raise RuntimeError("game changed or present counters disagree")
    if timings["truncated"] or not timings["frames"]:
        raise RuntimeError("incomplete timing window: check the scene and window length")
    result = {key: before[key] for key in ("program_id", "scm_rev", "renderer")}
    result.update(first_counter=before["presents"], last_counter=after["presents"],
                  wall_s=elapsed, presents_per_s=delta / elapsed, refresh_hz=refresh_hz,
                  intervals=timings["frames"], interval_fps=timings["fps"])
    for key in ("p50_ms", "p95_ms", "p99_ms", "max_ms", "stutters", "vsync_buckets"):
        result[key] = timings[key]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="127.0.0.1:6545")
    parser.add_argument("--seconds", type=float, default=24)
    parser.add_argument("--refresh-hz", type=float, default=60)
    args = parser.parse_args()
    emulator = Emulator(args.server)
    try:
        print(json.dumps(measure(emulator, args.seconds, args.refresh_hz)))
    finally:
        emulator.close()


if __name__ == "__main__":
    main()

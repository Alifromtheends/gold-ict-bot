#!/usr/bin/env python3
"""Continuously capture the macOS screen or Safari into a stable image path."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time


RUNNING = True


def handle_stop_signal(signum: int, _frame: object) -> None:
    global RUNNING
    RUNNING = False
    print(f"\nStopping capture loop after signal {signum}.", flush=True)


def parser() -> argparse.ArgumentParser:
    default_out_dir = Path("data/live_screen")
    p = argparse.ArgumentParser(
        description=(
            "Continuously capture your macOS screen or Safari window into "
            "a stable latest.png file that Oz can inspect on demand."
        ),
        epilog=(
            "Examples:\n"
            "  python3 live_screen_bridge.py --mode screen --interval 2\n"
            "  python3 live_screen_bridge.py --mode safari --interval 1 --archive\n"
            "  python3 live_screen_bridge.py --mode screen --once --out-dir /tmp/oz-live-screen"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--mode",
        choices=("screen", "safari"),
        default="screen",
        help="Capture the full screen or the current Safari front-window region.",
    )
    p.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="Seconds between captures in loop mode. Default: 2.0",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=default_out_dir,
        help=f"Directory for latest.png and latest.json. Default: {default_out_dir}",
    )
    p.add_argument(
        "--archive",
        action="store_true",
        help="Also save timestamped copies in a frames/ subdirectory.",
    )
    p.add_argument(
        "--cursor",
        action="store_true",
        help="Include the cursor in each capture.",
    )
    p.add_argument(
        "--once",
        action="store_true",
        help="Capture a single frame and exit.",
    )
    p.add_argument(
        "--count",
        type=int,
        default=0,
        help="Capture this many frames and exit. 0 means run until stopped.",
    )
    p.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-frame status output.",
    )
    return p


def ensure_binary(name: str) -> None:
    if shutil.which(name) is None:
        raise RuntimeError(f"Required macOS command not found: {name}")


def run_checked(command: list[str]) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        message = result.stderr.strip() or result.stdout.strip() or "unknown error"
        raise RuntimeError(f"{shlex.join(command)} failed: {message}")
    return result


def safari_region() -> dict[str, int]:
    ensure_binary("osascript")
    script = """
tell application "Safari"
    if not running then error "Safari is not running."
    if (count of windows) is 0 then error "Safari has no windows."
    set {x1, y1, x2, y2} to bounds of front window
    return (x1 as string) & "," & (y1 as string) & "," & (x2 as string) & "," & (y2 as string)
end tell
""".strip()
    result = run_checked(["osascript", "-e", script])
    raw = result.stdout.strip()
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if len(parts) != 4:
        raise RuntimeError(f"Unexpected Safari bounds response: {raw!r}")

    try:
        x1, y1, x2, y2 = (int(value) for value in parts)
    except ValueError as exc:
        raise RuntimeError(f"Could not parse Safari bounds: {raw!r}") from exc

    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    return {"x": x1, "y": y1, "width": width, "height": height}


def build_capture_command(mode: str, destination: Path, include_cursor: bool) -> tuple[list[str], dict[str, int] | None]:
    ensure_binary("screencapture")
    command = ["screencapture", "-x"]
    if include_cursor:
        command.append("-C")

    region = None
    if mode == "safari":
        region = safari_region()
        command.extend(
            [
                "-R",
                f'{region["x"]},{region["y"]},{region["width"]},{region["height"]}',
            ]
        )

    command.append(str(destination))
    return command, region


def write_text_atomic(path: Path, content: str) -> None:
    temp_path = path.with_name(f"{path.name}.tmp")
    temp_path.write_text(content, encoding="utf-8")
    os.replace(temp_path, path)


def capture_frame(
    mode: str,
    out_dir: Path,
    interval: float,
    include_cursor: bool,
    archive: bool,
    frame_index: int,
) -> dict[str, str | float | bool | dict[str, int]]:
    out_dir.mkdir(parents=True, exist_ok=True)

    latest_path = out_dir / "latest.png"
    temp_image_path = out_dir / "latest.tmp.png"
    metadata_path = out_dir / "latest.json"

    command, region = build_capture_command(mode, temp_image_path, include_cursor)
    run_checked(command)
    os.replace(temp_image_path, latest_path)

    timestamp = dt.datetime.now(dt.timezone.utc)
    timestamp_compact = timestamp.strftime("%Y%m%dT%H%M%S.%fZ")
    metadata: dict[str, str | float | bool | dict[str, int]] = {
        "captured_at_utc": timestamp.isoformat().replace("+00:00", "Z"),
        "frame_index": frame_index,
        "mode": mode,
        "interval_seconds": interval,
        "latest_image": str(latest_path.resolve()),
        "archive_enabled": archive,
    }

    if region is not None:
        metadata["region"] = region

    if archive:
        frames_dir = out_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        archived_path = frames_dir / f"frame_{frame_index:06d}_{timestamp_compact}.png"
        shutil.copy2(latest_path, archived_path)
        metadata["archived_image"] = str(archived_path.resolve())

    write_text_atomic(metadata_path, json.dumps(metadata, indent=2) + "\n")
    metadata["metadata_file"] = str(metadata_path.resolve())
    return metadata


def main() -> int:
    args = parser().parse_args()

    if args.interval <= 0:
        print("--interval must be greater than 0.", file=sys.stderr)
        return 2
    if args.count < 0:
        print("--count cannot be negative.", file=sys.stderr)
        return 2

    signal.signal(signal.SIGINT, handle_stop_signal)
    signal.signal(signal.SIGTERM, handle_stop_signal)

    out_dir = args.out_dir.expanduser().resolve()

    if not args.quiet:
        print(f"Capture mode: {args.mode}")
        print(f"Output directory: {out_dir}")
        print(f"Latest image path: {out_dir / 'latest.png'}")
        print(f"Metadata path: {out_dir / 'latest.json'}")
        if args.archive:
            print(f"Archive directory: {out_dir / 'frames'}")
        print("Stop with Ctrl-C.", flush=True)

    frame_index = 1
    while RUNNING:
        try:
            metadata = capture_frame(
                mode=args.mode,
                out_dir=out_dir,
                interval=args.interval,
                include_cursor=args.cursor,
                archive=args.archive,
                frame_index=frame_index,
            )
        except RuntimeError as exc:
            print(f"Capture failed: {exc}", file=sys.stderr)
            if args.mode == "safari":
                print(
                    "Safari mode may need Safari running, at least one open Safari window, "
                    "and a macOS Automation approval prompt to be accepted.",
                    file=sys.stderr,
                )
            print(
                "If macOS blocks the screenshot, grant Screen Recording permission to your terminal app.",
                file=sys.stderr,
            )
            return 1

        if not args.quiet:
            status = (
                f"[frame {frame_index}] {metadata['captured_at_utc']} -> "
                f"{metadata['latest_image']}"
            )
            if "archived_image" in metadata:
                status += f" (archived: {metadata['archived_image']})"
            print(status, flush=True)

        if args.once:
            break
        if args.count and frame_index >= args.count:
            break

        frame_index += 1
        sleep_deadline = time.monotonic() + args.interval
        while RUNNING:
            remaining = sleep_deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(remaining, 0.2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

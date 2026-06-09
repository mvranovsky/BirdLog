"""Scan data/raw/ (or --dir) for MP4s and print an OpenCV-verified summary table."""

import argparse
import sys
from pathlib import Path


def format_duration(total_seconds: float) -> str:
    total_seconds = int(total_seconds)
    h = total_seconds // 3600
    m = (total_seconds % 3600) // 60
    s = total_seconds % 60
    return f"{h}:{m:02d}:{s:02d}"


def check_file(path: Path) -> dict:
    import cv2  # imported here so the rest of the module works without cv2 at import time

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"file": path.name, "duration": "—", "resolution": "—", "fps": "—", "status": "ERROR: cannot open"}

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if fps <= 0 or frame_count <= 0:
        return {"file": path.name, "duration": "—", "resolution": "—", "fps": "—", "status": "ERROR: empty or unreadable"}

    duration = frame_count / fps
    return {
        "file": path.name,
        "duration": format_duration(duration),
        "resolution": f"{width}x{height}",
        "fps": f"{fps:.2f}",
        "status": "OK",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate MP4 footage files before BirdLog processing.")
    parser.add_argument("--dir", default="data/raw", help="Directory to scan (default: data/raw)")
    args = parser.parse_args()

    scan_dir = Path(args.dir)
    if not scan_dir.is_dir():
        print(f"ERROR: directory not found: {scan_dir}", file=sys.stderr)
        return 1

    mp4_files = sorted(scan_dir.glob("*.mp4"))
    if not mp4_files:
        print(f"No .mp4 files found in {scan_dir}")
        return 0

    rows = [check_file(p) for p in mp4_files]

    col_widths = {
        "file": max(len(r["file"]) for r in rows + [{"file": "File"}]),
        "duration": max(len(r["duration"]) for r in rows + [{"duration": "Duration"}]),
        "resolution": max(len(r["resolution"]) for r in rows + [{"resolution": "Resolution"}]),
        "fps": max(len(r["fps"]) for r in rows + [{"fps": "FPS"}]),
        "status": max(len(r["status"]) for r in rows + [{"status": "Status"}]),
    }

    def fmt_row(file, duration, resolution, fps, status):
        return (
            f"{file:<{col_widths['file']}}  "
            f"{duration:<{col_widths['duration']}}  "
            f"{resolution:<{col_widths['resolution']}}  "
            f"{fps:<{col_widths['fps']}}  "
            f"{status}"
        )

    header = fmt_row("File", "Duration", "Resolution", "FPS", "Status")
    separator = "-" * len(header)
    print(header)
    print(separator)
    for r in rows:
        print(fmt_row(r["file"], r["duration"], r["resolution"], r["fps"], r["status"]))

    has_error = any(r["status"].startswith("ERROR") for r in rows)
    if has_error:
        error_count = sum(1 for r in rows if r["status"].startswith("ERROR"))
        print(f"\n{error_count} file(s) have errors.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

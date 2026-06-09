"""
BirdLog — process a nest camera video for bird entry/exit events.

Usage:
    python scripts/process_video.py --video path/to/nest.mp4
    python scripts/process_video.py --video path/to/nest.mp4 --no-clips
    python scripts/process_video.py --video path/to/nest.mp4 --output results/
    python scripts/process_video.py --video path/to/nest.mp4 --config config/custom.yaml
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

import yaml

# Allow running from project root without installing the package
sys.path.insert(0, str(Path(__file__).parent.parent))

from birdlog.pipeline import Pipeline


def load_config(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    return cfg


def validate_config(cfg: dict) -> None:
    polygon = cfg.get("roi", {}).get("polygon", [])
    if not polygon:
        print(
            "Error: ROI polygon is not defined.\n"
            "Run first:  python scripts/setup_roi.py --video <your_video.mp4>",
            file=sys.stderr,
        )
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Detect bird entry/exit events in a nest camera video."
    )
    parser.add_argument("--video", required=True, help="Path to input MP4 (or RTSP URL)")
    parser.add_argument("--config", default="config/default.yaml", help="Path to config YAML")
    parser.add_argument("--output", help="Override output directory from config")
    parser.add_argument("--no-clips", action="store_true", help="Skip MP4 clip extraction")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: config file not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    cfg = load_config(str(config_path))
    validate_config(cfg)

    if args.output:
        cfg.setdefault("output", {})["dir"] = args.output

    # Make relative paths absolute relative to project root
    project_root = Path(__file__).parent.parent
    weights = cfg["detector"]["weights"]
    if not Path(weights).is_absolute():
        cfg["detector"]["weights"] = str(project_root / weights)

    output_dir = cfg["output"]["dir"]
    if not Path(output_dir).is_absolute():
        cfg["output"]["dir"] = str(project_root / output_dir)

    pipeline = Pipeline(args.video, cfg)
    events = list(pipeline.run(extract_clips=not args.no_clips))

    print(f"\n[BirdLog] {len(events)} event(s) detected.")
    if events:
        csv_path = Path(cfg["output"]["dir"]) / "events.csv"
        print(f"[BirdLog] Event log: {csv_path}")
        if not args.no_clips:
            clips_dir = Path(cfg["output"]["dir"]) / "clips"
            clip_count = sum(1 for e in events if e.get("clip_path"))
            print(f"[BirdLog] Clips saved: {clip_count} → {clips_dir}/")

    for e in events:
        print(
            f"  [{e['event_type'].upper():5}] "
            f"{e['timestamp_sec']:>8.1f}s  "
            f"track={e['track_id']}  "
            f"conf={e['confidence']:.2f}"
        )


if __name__ == "__main__":
    main()

"""
BirdLog Phase 2 — Extract bird bounding-box crops from Phase 1 event clips.

Re-runs YOLOv8 detection (no tracking) on each clip and saves a JPEG crop for
every bird detection that clears the confidence threshold.  Crops are padded by
10 px and clipped to frame boundaries before saving.

Usage:
    python scripts/extract_crops.py
    python scripts/extract_crops.py --clips-dir output/clips --crops-dir data/crops
    python scripts/extract_crops.py --config config/default.yaml --frame-skip 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import yaml

# Allow running from project root without installing the package
sys.path.insert(0, str(Path(__file__).parent.parent))

from birdlog.detector import Detector

_PAD = 10          # pixels of padding around each bounding box


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def extract_crops(
    clips_dir: Path,
    crops_dir: Path,
    detector: Detector,
    conf_threshold: float,
    frame_skip: int,
) -> tuple[int, int]:
    """Iterate over all *.mp4 clips and save crops.

    Returns
    -------
    (clips_processed, crops_saved)
    """
    crops_dir.mkdir(parents=True, exist_ok=True)

    mp4_files = sorted(clips_dir.glob("*.mp4"))
    if not mp4_files:
        print(f"[extract_crops] No *.mp4 files found in {clips_dir}")
        return 0, 0

    clips_processed = 0
    crops_saved = 0

    for clip_path in mp4_files:
        clip_stem = clip_path.stem
        cap = cv2.VideoCapture(str(clip_path))
        if not cap.isOpened():
            print(f"[extract_crops] WARNING: could not open {clip_path}, skipping.")
            continue

        frame_id = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_id % frame_skip == 0:
                h, w = frame.shape[:2]
                detections = detector.detect(frame)

                for det in detections:
                    if det.conf < conf_threshold:
                        continue

                    x1, y1, x2, y2 = det.bbox
                    # Apply padding, clamped to frame dims
                    x1p = max(0, int(x1) - _PAD)
                    y1p = max(0, int(y1) - _PAD)
                    x2p = min(w, int(x2) + _PAD)
                    y2p = min(h, int(y2) + _PAD)

                    crop = frame[y1p:y2p, x1p:x2p]
                    if crop.size == 0:
                        continue

                    # track_id is None for plain detect() — use "notk" as sentinel
                    tid = det.track_id if det.track_id is not None else "notk"
                    out_name = f"{clip_stem}_f{frame_id}_{tid}.jpg"
                    out_path = crops_dir / out_name
                    cv2.imwrite(str(out_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    crops_saved += 1

            frame_id += 1

        cap.release()
        clips_processed += 1
        print(f"[extract_crops] {clip_stem}: processed {frame_id} frames")

    return clips_processed, crops_saved


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract YOLO bird-crop JPEGs from Phase 1 event clips."
    )
    parser.add_argument(
        "--clips-dir",
        default="output/clips",
        help="Directory containing Phase 1 MP4 clips (default: output/clips)",
    )
    parser.add_argument(
        "--crops-dir",
        default="data/crops",
        help="Output directory for crop JPEGs (default: data/crops)",
    )
    parser.add_argument(
        "--config",
        default="config/default.yaml",
        help="Path to config YAML (default: config/default.yaml)",
    )
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=5,
        help="Sample every Nth frame from each clip (default: 5)",
    )
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = project_root / config_path
    if not config_path.exists():
        print(f"Error: config file not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    cfg = load_config(str(config_path))
    det_cfg = cfg.get("detector", {})

    # Resolve weights path
    weights = det_cfg.get("weights", "models/yolov8s.pt")
    if not Path(weights).is_absolute():
        weights = str(project_root / weights)

    conf_threshold = det_cfg.get("conf", 0.55)

    # Resolve clips / crops dirs
    clips_dir = Path(args.clips_dir)
    if not clips_dir.is_absolute():
        clips_dir = project_root / clips_dir

    crops_dir = Path(args.crops_dir)
    if not crops_dir.is_absolute():
        crops_dir = project_root / crops_dir

    print(f"[extract_crops] Loading detector from {weights}")
    try:
        detector = Detector(
            weights=weights,
            conf=conf_threshold,
            iou=det_cfg.get("iou", 0.5),
        )
    except ImportError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"[extract_crops] Scanning clips in: {clips_dir}")
    print(f"[extract_crops] Saving crops to:   {crops_dir}")
    print(f"[extract_crops] Frame skip: every {args.frame_skip} frames, conf > {conf_threshold}")

    clips_processed, crops_saved = extract_crops(
        clips_dir=clips_dir,
        crops_dir=crops_dir,
        detector=detector,
        conf_threshold=conf_threshold,
        frame_skip=args.frame_skip,
    )

    print(
        f"\n[extract_crops] Done. "
        f"{clips_processed} clip(s) processed, {crops_saved} crop(s) saved → {crops_dir}/"
    )


if __name__ == "__main__":
    main()

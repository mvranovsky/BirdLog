"""
Interactive ROI selector for BirdLog.

Usage:
    python scripts/setup_roi.py --video path/to/nest.mp4
    python scripts/setup_roi.py --video path/to/nest.mp4 --config config/default.yaml
    python scripts/setup_roi.py --video path/to/nest.mp4 --frame 300

Controls:
    Left-click    Add a polygon vertex
    Right-click   Remove the last vertex
    Enter         Confirm and save polygon to config
    Escape        Cancel without saving
    c             Confirm and save polygon to config (alias for Enter)
    r             Reset all vertices
    q             Quit without saving (alias for Escape)
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f) or {}


def save_config(config_path: str, config: dict) -> None:
    with open(config_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)


def get_frame(video_path: str, frame_number: int = 0) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: cannot open {video_path!r}", file=sys.stderr)
        sys.exit(1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        print(f"Error: cannot read frame {frame_number}", file=sys.stderr)
        sys.exit(1)
    return frame


def draw_overlay(frame: np.ndarray, points: list[tuple[int, int]]) -> np.ndarray:
    overlay = frame.copy()
    if len(points) >= 2:
        pts = np.array(points, dtype=np.int32)
        cv2.polylines(overlay, [pts], isClosed=len(points) > 2, color=(0, 255, 0), thickness=2)
        if len(points) > 2:
            cv2.fillPoly(overlay, [pts], color=(0, 255, 0))
            overlay = cv2.addWeighted(frame, 0.6, overlay, 0.4, 0)
    for i, (x, y) in enumerate(points):
        cv2.circle(overlay, (x, y), 5, (0, 0, 255), -1)
        cv2.putText(overlay, str(i + 1), (x + 8, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    instructions = [
        "Left-click: add vertex",
        "Right-click: remove last",
        "[Enter/c] confirm  [r] reset  [Esc/q] quit",
        f"Vertices: {len(points)}",
    ]
    y_offset = 20
    for line in instructions:
        cv2.putText(overlay, line, (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        y_offset += 22
    return overlay


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactively define nest entrance ROI polygon.")
    parser.add_argument("--video", required=True, help="Path to a nest camera MP4 file")
    parser.add_argument("--config", default="config/default.yaml", help="Config file to update")
    parser.add_argument("--frame", type=int, default=0, help="Frame index to display (default: 0)")
    args = parser.parse_args()

    frame = get_frame(args.video, args.frame)
    config = load_config(args.config)

    points: list[tuple[int, int]] = []

    def on_mouse(event: int, x: int, y: int, flags: int, param: None) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    window = "BirdLog — ROI Setup"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_mouse)

    print(
        "Draw the nest entrance polygon. "
        "Press Enter (or c) to confirm, Escape (or q) to quit without saving."
    )

    CONFIRM_KEYS = {13, ord("c")}   # 13 = Enter / Return
    CANCEL_KEYS  = {27, ord("q")}   # 27 = Escape

    while True:
        display = draw_overlay(frame, points)
        cv2.imshow(window, display)
        key = cv2.waitKey(30) & 0xFF

        if key in CONFIRM_KEYS:
            if len(points) < 3:
                print("Need at least 3 vertices to define a polygon.")
                continue
            config.setdefault("roi", {})["polygon"] = [[int(x), int(y)] for x, y in points]
            save_config(args.config, config)
            print(f"ROI saved to {args.config}:")
            for p in points:
                print(f"  {p}")
            break
        elif key == ord("r"):
            points.clear()
            print("Points reset.")
        elif key in CANCEL_KEYS:
            print("Quit without saving.")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

from __future__ import annotations
import time
from pathlib import Path
from typing import Generator

import cv2

from .detector import Detector
from .roi import ROIStateTracker
from .clipper import Clipper
from .logger import EventLogger


class Pipeline:
    """
    Main processing pipeline. Accepts a video file path or an RTSP URL.

    Usage:
        pipeline = Pipeline("nest_video.mp4", config)
        for event in pipeline.run():
            print(event)
    """

    def __init__(self, source: str, config: dict) -> None:
        self._source = source
        self._cfg = config

        det_cfg = config["detector"]
        self._detector = Detector(
            weights=det_cfg["weights"],
            conf=det_cfg["conf"],
            iou=det_cfg["iou"],
        )
        self._frame_skip = int(det_cfg.get("frame_skip", 3))

        roi_cfg = config["roi"]
        self._roi_tracker = ROIStateTracker(
            polygon_coords=roi_cfg["polygon"],
            debounce_frames=config["tracking"]["debounce_frames"],
        )

        out_cfg = config["output"]
        self._output_dir = Path(out_cfg["dir"])
        self._clipper = Clipper(
            before_sec=float(out_cfg["clip_before_sec"]),
            after_sec=float(out_cfg["clip_after_sec"]),
        )

        csv_path = self._output_dir / "events.csv"
        self._logger = EventLogger(csv_path)

        self._extract_clips = True  # overrideable after construction

    def run(self, extract_clips: bool = True) -> Generator[dict, None, None]:
        """
        Process the video source. Yields event dicts and writes CSV + clips.
        """
        self._extract_clips = extract_clips
        cap = cv2.VideoCapture(self._source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {self._source!r}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_stem = Path(self._source).stem if not self._source.startswith("rtsp") else "stream"

        print(f"[BirdLog] Source: {self._source}")
        print(f"[BirdLog] FPS: {fps:.1f}  |  Frames: {total_frames}  |  "
              f"Processing every {self._frame_skip} frames")

        frame_id = 0
        processed = 0
        start_wall = time.monotonic()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_id += 1
                if frame_id % self._frame_skip != 0:
                    continue

                processed += 1
                tracks = self._detector.track(frame)

                for det in tracks:
                    event_type = self._roi_tracker.update(det.track_id, det.centroid)

                    if event_type in ("entry", "exit"):
                        timestamp_sec = frame_id / fps
                        clip_path = self._maybe_extract_clip(
                            video_stem, event_type, timestamp_sec
                        )
                        event = dict(
                            video_file=self._source,
                            event_type=event_type,
                            timestamp_sec=round(timestamp_sec, 3),
                            frame_id=frame_id,
                            track_id=det.track_id,
                            confidence=round(det.conf, 3),
                            clip_path=str(clip_path) if clip_path else "",
                        )
                        self._logger.log(**event)
                        yield event

                    elif event_type == "hover":
                        timestamp_sec = frame_id / fps
                        print(f"[BirdLog] Hover detected — track {det.track_id} "
                              f"at {timestamp_sec:.1f}s")

        finally:
            cap.release()
            self._logger.close()
            elapsed = time.monotonic() - start_wall
            print(f"[BirdLog] Done. {processed} frames processed in {elapsed:.1f}s.")

    def _maybe_extract_clip(
        self, video_stem: str, event_type: str, timestamp_sec: float
    ) -> Path | None:
        if not self._extract_clips or self._source.startswith("rtsp"):
            return None
        clips_dir = self._output_dir / "clips"
        filename = f"{video_stem}_{event_type}_{timestamp_sec:.1f}s.mp4"
        output_path = clips_dir / filename
        try:
            self._clipper.extract(self._source, timestamp_sec, output_path)
            return output_path
        except RuntimeError as e:
            print(f"[BirdLog] Warning: clip extraction failed — {e}")
            return None

from __future__ import annotations
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Generator

import cv2

from .detector import Detector
from .roi import ROI, ROIStateTracker
from .clipper import Clipper
from .logger import EventLogger

logger = logging.getLogger(__name__)


class Pipeline:
    """
    Main processing pipeline. Accepts a video file path or an RTSP URL.

    Usage:
        pipeline = Pipeline(config)
        for event in pipeline.run("nest_video.mp4"):
            print(event)
    """

    def __init__(self, config: dict) -> None:
        self._cfg = config

        det_cfg = config["detector"]
        self._detector = Detector(
            weights=det_cfg["weights"],
            conf=det_cfg["conf"],
            iou=det_cfg.get("iou", 0.5),
        )
        self._frame_skip = int(det_cfg.get("frame_skip", 3))

        roi_cfg = config["roi"]
        roi = ROI(roi_cfg["polygon"])
        self._roi_tracker = ROIStateTracker(
            roi=roi,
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

        live_cfg = config.get("live", {})
        self._reconnect_attempts = int(live_cfg.get("reconnect_attempts", 5))
        self._reconnect_delay_sec = float(live_cfg.get("reconnect_delay_sec", 3))

    @staticmethod
    def _source_is_rtsp(source: str) -> bool:
        """Return True if *source* is an RTSP or RTSPS URL."""
        lowered = source.lower()
        return lowered.startswith("rtsp://") or lowered.startswith("rtsps://")

    def _frame_generator(
        self, source: str
    ) -> Generator[tuple[int, object], None, None]:
        """
        Yield (frame_id, frame) tuples, stepping by *frame_skip* frames.

        For file sources, uses ``cap.set(cv2.CAP_PROP_POS_FRAMES, ...)`` to
        skip frames efficiently rather than reading and discarding them.
        For RTSP/RTSPS sources the set() call is a no-op; frames are read
        sequentially and non-target frames are simply discarded.

        RTSP reconnect logic
        --------------------
        When the source is an RTSP stream, consecutive read failures are
        counted.  After *reconnect_attempts* consecutive failures the method
        logs a warning and tears down the current ``VideoCapture``, waits
        *reconnect_delay_sec* seconds, and opens a fresh one.  A successful
        read resets the failure counter to 0.  ``frame_id`` continues to
        increment across reconnects so the caller always sees a monotonically
        increasing counter; ByteTrack track-ID continuity is broken across a
        reconnect, which is acceptable.
        """
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source!r}")

        is_rtsp = self._source_is_rtsp(source)
        frame_id = 0
        consecutive_failures = 0

        try:
            while True:
                if not is_rtsp:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)

                try:
                    ret, frame = cap.read()
                except Exception as exc:  # pragma: no cover — defensive catch
                    logger.warning("[BirdLog] cap.read() raised an exception: %s", exc)
                    ret = False
                    frame = None

                if not ret:
                    if not is_rtsp:
                        # File source — end of stream, stop normally.
                        break

                    # RTSP source — count the failure and possibly reconnect.
                    consecutive_failures += 1
                    logger.warning(
                        "[BirdLog] RTSP read failed (consecutive failures: %d/%d)",
                        consecutive_failures,
                        self._reconnect_attempts,
                    )

                    if consecutive_failures >= self._reconnect_attempts:
                        logger.warning(
                            "[BirdLog] Reconnect threshold reached — "
                            "attempting to reconnect to %r",
                            source,
                        )
                        cap.release()
                        time.sleep(self._reconnect_delay_sec)
                        cap = cv2.VideoCapture(source)
                        if cap.isOpened():
                            logger.warning(
                                "[BirdLog] Reconnected successfully to %r "
                                "(frame_id=%d; track continuity reset)",
                                source,
                                frame_id,
                            )
                        else:
                            logger.warning(
                                "[BirdLog] Reconnect attempt failed for %r — "
                                "will keep retrying",
                                source,
                            )
                        # Reset the counter whether the reconnect succeeded or
                        # not so the next batch of failures is counted fresh.
                        consecutive_failures = 0

                    # Either way, do not yield for this failed read; try again.
                    continue

                # Successful read — reset the failure counter.
                consecutive_failures = 0
                yield frame_id, frame
                frame_id += self._frame_skip

        finally:
            cap.release()

    def run(self, source: str, extract_clips: bool = True) -> Generator[dict, None, None]:
        """
        Process the video source. Yields event dicts and writes CSV + clips.
        """
        is_rtsp = self._source_is_rtsp(source)
        video_stem = Path(source).stem if not is_rtsp else "stream"

        cap_probe = cv2.VideoCapture(source)
        fps = cap_probe.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap_probe.get(cv2.CAP_PROP_FRAME_COUNT))
        cap_probe.release()

        print(f"[BirdLog] Source: {source}")
        if not is_rtsp:
            print(
                f"[BirdLog] FPS: {fps:.1f}  |  Frames: {total_frames}  |  "
                f"Processing every {self._frame_skip} frames"
            )
        else:
            print(f"[BirdLog] Live RTSP mode — wall-clock timestamps, no clip extraction")

        processed = 0
        start_wall = time.monotonic()

        try:
            for frame_id, frame in self._frame_generator(source):
                processed += 1
                tracks = self._detector.track(frame)

                for det in tracks:
                    event_type = self._roi_tracker.update(det.track_id, det.centroid)

                    if event_type in ("entry", "exit"):
                        if is_rtsp:
                            # Wall-clock timestamp for live mode
                            timestamp_sec = datetime.now().timestamp()
                        else:
                            timestamp_sec = frame_id / fps

                        clip_path = None
                        if extract_clips and not is_rtsp:
                            clip_path = self._maybe_extract_clip(
                                source, video_stem, event_type, timestamp_sec
                            )

                        event = dict(
                            video_file="stream" if is_rtsp else Path(source).name,
                            event_type=event_type,
                            timestamp_sec=round(timestamp_sec, 3),
                            frame_id=frame_id,
                            track_id=det.track_id,
                            confidence=round(det.conf, 3),
                            clip_path=str(clip_path) if clip_path else "",
                        )
                        self._logger.log(**event)

                        # One-line stdout summary
                        print(
                            f"[BirdLog] {event_type.upper():5}  "
                            f"t={timestamp_sec:.2f}s  "
                            f"frame={frame_id}  "
                            f"track={det.track_id}  "
                            f"conf={det.conf:.2f}"
                            + (f"  clip={clip_path}" if clip_path else "")
                        )

                        yield event

                    elif event_type == "hover":
                        timestamp_sec = frame_id / fps if not is_rtsp else datetime.now().timestamp()
                        print(
                            f"[BirdLog] Hover detected — track {det.track_id} "
                            f"at {timestamp_sec:.1f}s"
                        )

        finally:
            self._logger.close()
            elapsed = time.monotonic() - start_wall
            print(f"[BirdLog] Done. {processed} frames processed in {elapsed:.1f}s.")

    def _maybe_extract_clip(
        self,
        source: str,
        video_stem: str,
        event_type: str,
        timestamp_sec: float,
    ) -> Path | None:
        clips_dir = self._output_dir / "clips"
        filename = f"{video_stem}_{event_type}_{timestamp_sec:.1f}s.mp4"
        output_path = clips_dir / filename
        try:
            return self._clipper.extract_around(source, timestamp_sec, output_path)
        except RuntimeError as e:
            print(f"[BirdLog] Warning: clip extraction failed — {e}")
            return None

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np


BIRD_CLASS_ID = 14  # COCO class index for "bird"


@dataclass
class Detection:
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 (pixels)
    conf: float
    track_id: int | None = None

    @property
    def centroid(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)


class Detector:
    def __init__(self, weights: str, conf: float = 0.55, iou: float = 0.5) -> None:
        try:
            import torch
            from ultralytics import YOLO
        except ImportError as e:
            raise ImportError(
                "ultralytics and torch are required. "
                "Install with: pip install torch torchvision "
                "--index-url https://download.pytorch.org/whl/cu121 && "
                "pip install ultralytics"
            ) from e

        weights_path = Path(weights)
        self._model = YOLO(str(weights_path))
        self._conf = conf
        self._iou = iou

        import torch
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Run detection on a single BGR frame. Returns bird detections only."""
        results = self._model.predict(
            frame,
            conf=self._conf,
            iou=self._iou,
            classes=[BIRD_CLASS_ID],
            device=self._device,
            verbose=False,
        )
        detections = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                detections.append(Detection(
                    bbox=(x1, y1, x2, y2),
                    conf=float(box.conf[0]),
                ))
        return detections

    def track(self, frame: np.ndarray) -> List[Detection]:
        """Run detection + ByteTrack on a single BGR frame."""
        results = self._model.track(
            frame,
            conf=self._conf,
            iou=self._iou,
            classes=[BIRD_CLASS_ID],
            device=self._device,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False,
        )
        detections = []
        for r in results:
            for box in r.boxes:
                if box.id is None:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                detections.append(Detection(
                    bbox=(x1, y1, x2, y2),
                    conf=float(box.conf[0]),
                    track_id=int(box.id[0]),
                ))
        return detections

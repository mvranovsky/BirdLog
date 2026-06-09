from __future__ import annotations
from collections import namedtuple  # noqa: F401 (used in Detection base class)
from pathlib import Path
from typing import List

import numpy as np


# COCO class indices used for detection
BIRD_CLASS_ID = 14   # "bird"
CAT_CLASS_ID = 15    # "cat" — included as a fallback / robustness measure

class Detection(namedtuple("Detection", ["bbox", "conf", "track_id", "class_name"])):
    """Detection(bbox, conf, track_id, class_name) namedtuple with a centroid helper."""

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
            classes=[BIRD_CLASS_ID, CAT_CLASS_ID],
            device=self._device,
            verbose=False,
        )
        detections = []
        for r in results:
            names = r.names  # {class_id: class_name}
            for box in r.boxes:
                cls_id = int(box.cls[0])
                # Filter to bird detections only; cat class is included upstream
                # to help the tracker when lighting makes birds look ambiguous,
                # but we only surface bird hits to the pipeline.
                if cls_id != BIRD_CLASS_ID:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                detections.append(Detection(
                    bbox=(x1, y1, x2, y2),
                    conf=float(box.conf[0]),
                    track_id=None,
                    class_name=names.get(cls_id, "bird"),
                ))
        return detections

    def track(self, frame: np.ndarray) -> List[Detection]:
        """Run detection + ByteTrack on a single BGR frame.

        Queries both COCO class 14 (bird) and 15 (cat) so that ByteTrack can
        maintain continuous track IDs even when detector confidence is
        borderline; only confirmed bird detections are returned to the caller.
        """
        results = self._model.track(
            frame,
            conf=self._conf,
            iou=self._iou,
            classes=[BIRD_CLASS_ID, CAT_CLASS_ID],
            device=self._device,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False,
        )
        detections = []
        for r in results:
            names = r.names
            for box in r.boxes:
                if box.id is None:
                    continue
                cls_id = int(box.cls[0])
                # Return bird detections only.
                if cls_id != BIRD_CLASS_ID:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                detections.append(Detection(
                    bbox=(x1, y1, x2, y2),
                    conf=float(box.conf[0]),
                    track_id=int(box.id[0]),
                    class_name=names.get(cls_id, "bird"),
                ))
        return detections

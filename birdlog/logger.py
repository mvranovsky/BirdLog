from __future__ import annotations
import csv
from pathlib import Path
from typing import Any


FIELDS = [
    "video_file",
    "event_type",
    "timestamp_sec",
    "frame_id",
    "track_id",
    "confidence",
    "clip_path",
    "sex",       # populated in Phase 2
    "prey",      # populated in Phase 3
]


class EventLogger:
    def __init__(self, csv_path: str | Path) -> None:
        self._path = Path(csv_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self._path, "a", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=FIELDS)
        if self._path.stat().st_size == 0:
            self._writer.writeheader()
            self._file.flush()

    def log(self, **kwargs: Any) -> None:
        row = {f: kwargs.get(f, "") for f in FIELDS}
        self._writer.writerow(row)
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "EventLogger":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

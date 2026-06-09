from __future__ import annotations
import subprocess
from pathlib import Path


class Clipper:
    def __init__(self, before_sec: float = 5.0, after_sec: float = 10.0) -> None:
        self._before = before_sec
        self._after = after_sec
        self._check_ffmpeg()

    @staticmethod
    def _check_ffmpeg() -> None:
        result = subprocess.run(
            ["ffmpeg", "-version"], capture_output=True
        )
        if result.returncode != 0:
            raise RuntimeError("ffmpeg not found. Install it via your package manager.")

    def extract(
        self,
        video_path: str | Path,
        timestamp_sec: float,
        output_path: str | Path,
    ) -> Path:
        """
        Extract a clip around `timestamp_sec` using stream-copy (no re-encode).
        Returns the output path.
        """
        start = max(0.0, timestamp_sec - self._before)
        duration = self._before + self._after

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            "ffmpeg",
            "-y",               # overwrite without prompt
            "-ss", f"{start:.3f}",
            "-i", str(video_path),
            "-t", f"{duration:.3f}",
            "-c", "copy",
            "-avoid_negative_ts", "1",
            str(output_path),
        ]
        result = subprocess.run(cmd, capture_output=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"ffmpeg clip extraction failed:\n{result.stderr.decode()}"
            )
        return output_path

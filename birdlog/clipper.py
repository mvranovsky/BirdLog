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
        start_sec: float,
        end_sec: float,
        output_path: str | Path,
    ) -> Path | None:
        """
        Extract the segment [start_sec, end_sec] from *video_path* using
        FFmpeg stream-copy (no re-encode — fast and lossless).

        Returns the output Path on success, or None if the source is an
        RTSP URL (live mode has no seekable source — skipped silently).
        """
        video_path = str(video_path)

        # Live RTSP streams are not seekable; skip silently.
        if video_path.lower().startswith("rtsp://"):
            return None

        start_sec = max(0.0, start_sec)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            "ffmpeg",
            "-y",                           # overwrite without prompt
            "-ss", f"{start_sec:.3f}",
            "-i", video_path,
            "-to", f"{end_sec:.3f}",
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

    def extract_around(
        self,
        video_path: str | Path,
        timestamp_sec: float,
        output_path: str | Path,
    ) -> Path | None:
        """
        Convenience wrapper: extract a window centred on *timestamp_sec*
        using the before/after margins set at construction time.

        Returns the output Path, or None for RTSP sources.
        """
        start = max(0.0, timestamp_sec - self._before)
        end = timestamp_sec + self._after
        return self.extract(video_path, start, end, output_path)

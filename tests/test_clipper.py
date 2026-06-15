"""Tests for birdlog/clipper.py — Clipper FFmpeg wrapper."""
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


# Patch _check_ffmpeg for the whole module so Clipper can be instantiated freely
@pytest.fixture(autouse=True)
def mock_ffmpeg_present():
    ok = MagicMock()
    ok.returncode = 0
    with patch("subprocess.run", return_value=ok):
        yield


from birdlog.clipper import Clipper


def test_extract_returns_none_for_rtsp_url():
    c = Clipper(before_sec=5.0, after_sec=10.0)
    result = c.extract("rtsp://user:pass@192.168.1.1/stream", 10.0, 25.0, "/tmp/clip.mp4")
    assert result is None


def test_extract_returns_none_for_rtsps_url():
    c = Clipper()
    result = c.extract("RTSP://example.com/live", 0.0, 5.0, "/tmp/clip.mp4")
    assert result is None


def test_extract_calls_ffmpeg_with_correct_args(tmp_path):
    out = tmp_path / "clip.mp4"
    success = MagicMock()
    success.returncode = 0
    with patch("subprocess.run", return_value=success) as mock_run:
        c = Clipper()
        result = c.extract("video.mp4", 5.0, 20.0, str(out))

    call_args = mock_run.call_args[0][0]
    assert call_args[0] == "ffmpeg"
    assert "-ss" in call_args
    assert "5.000" in call_args
    assert "-to" in call_args
    assert "20.000" in call_args
    assert "-c" in call_args
    assert "copy" in call_args
    assert str(out) in call_args
    assert result == out


def test_extract_clamps_negative_start_to_zero(tmp_path):
    out = tmp_path / "clip.mp4"
    success = MagicMock()
    success.returncode = 0
    with patch("subprocess.run", return_value=success) as mock_run:
        c = Clipper()
        c.extract("video.mp4", -3.0, 5.0, str(out))

    call_args = mock_run.call_args[0][0]
    ss_idx = call_args.index("-ss")
    assert call_args[ss_idx + 1] == "0.000"


def test_extract_raises_on_ffmpeg_failure(tmp_path):
    out = tmp_path / "clip.mp4"
    c = Clipper()  # autouse fixture provides returncode=0 here
    fail = MagicMock()
    fail.returncode = 1
    fail.stderr = b"some ffmpeg error"
    with patch("subprocess.run", return_value=fail):
        with pytest.raises(RuntimeError, match="ffmpeg clip extraction failed"):
            c.extract("video.mp4", 0.0, 10.0, str(out))


def test_extract_around_computes_window(tmp_path):
    out = tmp_path / "clip.mp4"
    success = MagicMock()
    success.returncode = 0
    with patch("subprocess.run", return_value=success) as mock_run:
        c = Clipper(before_sec=5.0, after_sec=10.0)
        c.extract_around("video.mp4", 30.0, str(out))

    call_args = mock_run.call_args[0][0]
    ss_idx = call_args.index("-ss")
    to_idx = call_args.index("-to")
    assert call_args[ss_idx + 1] == "25.000"   # 30 - 5
    assert call_args[to_idx + 1] == "40.000"   # 30 + 10


def test_extract_around_clamps_window_at_video_start(tmp_path):
    out = tmp_path / "clip.mp4"
    success = MagicMock()
    success.returncode = 0
    with patch("subprocess.run", return_value=success) as mock_run:
        c = Clipper(before_sec=10.0, after_sec=10.0)
        c.extract_around("video.mp4", 3.0, str(out))

    call_args = mock_run.call_args[0][0]
    ss_idx = call_args.index("-ss")
    assert call_args[ss_idx + 1] == "0.000"


def test_extract_around_returns_none_for_rtsp():
    c = Clipper()
    result = c.extract_around("rtsp://cam/stream", 30.0, "/tmp/out.mp4")
    assert result is None

"""Tests for scripts/validate_footage.py."""
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from validate_footage import check_file, format_duration, main


# ---------------------------------------------------------------------------
# format_duration
# ---------------------------------------------------------------------------

def test_format_duration_zero():
    assert format_duration(0) == "0:00:00"


def test_format_duration_seconds_only():
    assert format_duration(45) == "0:00:45"


def test_format_duration_minutes_and_seconds():
    assert format_duration(90) == "0:01:30"


def test_format_duration_full_hour():
    assert format_duration(3600) == "1:00:00"


def test_format_duration_hours_minutes_seconds():
    assert format_duration(3723) == "1:02:03"


def test_format_duration_truncates_float():
    # 1.9 seconds should truncate to 1, not round to 2
    assert format_duration(1.9) == "0:00:01"


# ---------------------------------------------------------------------------
# check_file — mocking cv2.VideoCapture
# ---------------------------------------------------------------------------

def _make_cap(opened=True, fps=25.0, frame_count=500, width=1920, height=1080):
    import cv2 as _cv2
    cap = MagicMock()
    cap.isOpened.return_value = opened
    cap.get.side_effect = lambda prop: {
        _cv2.CAP_PROP_FPS: fps,
        _cv2.CAP_PROP_FRAME_COUNT: frame_count,
        _cv2.CAP_PROP_FRAME_WIDTH: float(width),
        _cv2.CAP_PROP_FRAME_HEIGHT: float(height),
    }.get(prop, 0.0)
    return cap


def test_check_file_returns_ok_for_valid_video(tmp_path):
    fake_path = tmp_path / "nest.mp4"
    cap = _make_cap(fps=25.0, frame_count=500, width=1920, height=1080)
    with patch("cv2.VideoCapture", return_value=cap):
        result = check_file(fake_path)
    assert result["status"] == "OK"
    assert result["file"] == "nest.mp4"
    assert result["resolution"] == "1920x1080"
    assert result["fps"] == "25.00"


def test_check_file_duration_is_correct(tmp_path):
    fake_path = tmp_path / "clip.mp4"
    # 25 fps × 500 frames = 20 seconds
    cap = _make_cap(fps=25.0, frame_count=500)
    with patch("cv2.VideoCapture", return_value=cap):
        result = check_file(fake_path)
    assert result["duration"] == "0:00:20"


def test_check_file_returns_error_when_cannot_open(tmp_path):
    fake_path = tmp_path / "corrupt.mp4"
    cap = _make_cap(opened=False)
    with patch("cv2.VideoCapture", return_value=cap):
        result = check_file(fake_path)
    assert result["status"] == "ERROR: cannot open"
    assert result["duration"] == "—"


def test_check_file_returns_error_when_fps_is_zero(tmp_path):
    fake_path = tmp_path / "bad.mp4"
    cap = _make_cap(fps=0.0, frame_count=100)
    with patch("cv2.VideoCapture", return_value=cap):
        result = check_file(fake_path)
    assert result["status"] == "ERROR: empty or unreadable"


def test_check_file_returns_error_when_frame_count_is_zero(tmp_path):
    fake_path = tmp_path / "empty.mp4"
    cap = _make_cap(fps=25.0, frame_count=0)
    with patch("cv2.VideoCapture", return_value=cap):
        result = check_file(fake_path)
    assert result["status"] == "ERROR: empty or unreadable"


def test_check_file_releases_cap_on_success(tmp_path):
    fake_path = tmp_path / "nest.mp4"
    cap = _make_cap()
    with patch("cv2.VideoCapture", return_value=cap):
        check_file(fake_path)
    cap.release.assert_called_once()


# ---------------------------------------------------------------------------
# main — integration of the CLI entry point
# ---------------------------------------------------------------------------

def test_main_returns_1_for_missing_directory(tmp_path):
    missing = tmp_path / "nonexistent"
    with patch("sys.argv", ["validate_footage.py", "--dir", str(missing)]):
        assert main() == 1


def test_main_returns_0_when_no_mp4s_found(tmp_path):
    with patch("sys.argv", ["validate_footage.py", "--dir", str(tmp_path)]):
        assert main() == 0


def test_main_returns_0_when_all_files_ok(tmp_path):
    (tmp_path / "nest.mp4").touch()
    cap = _make_cap()
    with patch("sys.argv", ["validate_footage.py", "--dir", str(tmp_path)]), \
         patch("cv2.VideoCapture", return_value=cap):
        assert main() == 0


def test_main_returns_1_when_any_file_has_error(tmp_path):
    (tmp_path / "bad.mp4").touch()
    cap = _make_cap(opened=False)
    with patch("sys.argv", ["validate_footage.py", "--dir", str(tmp_path)]), \
         patch("cv2.VideoCapture", return_value=cap):
        assert main() == 1

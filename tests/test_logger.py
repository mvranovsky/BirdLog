"""Tests for birdlog/logger.py — EventLogger CSV writer."""
import csv
from pathlib import Path

import pytest
from birdlog.logger import EventLogger, FIELDS


def test_logger_writes_header_to_new_file(tmp_path):
    path = tmp_path / "events.csv"
    with EventLogger(path) as log:
        pass  # just open and close
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
    assert header == FIELDS


def test_logger_does_not_duplicate_header_on_reopen(tmp_path):
    path = tmp_path / "events.csv"
    with EventLogger(path) as log:
        log.log(video_file="v.mp4", event_type="entry", timestamp_sec=1.0)
    with EventLogger(path) as log:
        log.log(video_file="v.mp4", event_type="exit", timestamp_sec=2.0)
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    # row 0 = header, row 1 = first event, row 2 = second event, no second header
    assert rows[0] == FIELDS
    assert len(rows) == 3


def test_logger_writes_all_fields(tmp_path):
    path = tmp_path / "events.csv"
    with EventLogger(path) as log:
        log.log(
            video_file="nest.mp4",
            event_type="entry",
            timestamp_sec=42.5,
            frame_id=1275,
            track_id=3,
            confidence=0.91,
            clip_path="output/clips/clip.mp4",
            sex="male",
            prey="rodent",
        )
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        row = next(reader)
    assert row["video_file"] == "nest.mp4"
    assert row["event_type"] == "entry"
    assert row["timestamp_sec"] == "42.5"
    assert row["frame_id"] == "1275"
    assert row["confidence"] == "0.91"
    assert row["sex"] == "male"
    assert row["prey"] == "rodent"


def test_logger_missing_fields_default_to_empty(tmp_path):
    path = tmp_path / "events.csv"
    with EventLogger(path) as log:
        log.log(video_file="v.mp4", event_type="exit", timestamp_sec=10.0)
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        row = next(reader)
    assert row["sex"] == ""
    assert row["prey"] == ""
    assert row["clip_path"] == ""


def test_logger_appends_multiple_rows(tmp_path):
    path = tmp_path / "events.csv"
    with EventLogger(path) as log:
        for i in range(5):
            log.log(video_file="v.mp4", event_type="entry", timestamp_sec=float(i))
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 5
    assert [r["timestamp_sec"] for r in rows] == ["0.0", "1.0", "2.0", "3.0", "4.0"]


def test_logger_creates_parent_directories(tmp_path):
    path = tmp_path / "deep" / "nested" / "events.csv"
    with EventLogger(path) as log:
        log.log(video_file="v.mp4", event_type="entry", timestamp_sec=1.0)
    assert path.exists()


def test_logger_context_manager_closes_file(tmp_path):
    path = tmp_path / "events.csv"
    with EventLogger(path) as log:
        assert not log._file.closed
    assert log._file.closed

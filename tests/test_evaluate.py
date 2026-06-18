"""Tests for scripts/evaluate.py — matching logic and CSV loading."""
import csv
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from evaluate import _match, _f1, _load_ground_truth, _load_predictions


# ---------------------------------------------------------------------------
# Fixtures — reusable event dicts
# ---------------------------------------------------------------------------

def _gt(video, etype, t):
    return {"video_file": video, "event_type": etype, "timestamp_sec": t, "_line": 2}


def _pred(video, etype, t):
    return {"video_file": video, "event_type": etype, "timestamp_sec": t, "_line": 2}


# ---------------------------------------------------------------------------
# _f1
# ---------------------------------------------------------------------------

def test_f1_perfect():
    assert _f1(1.0, 1.0) == pytest.approx(1.0)


def test_f1_zero_when_both_zero():
    assert _f1(0.0, 0.0) == 0.0


def test_f1_harmonic_mean():
    assert _f1(0.5, 1.0) == pytest.approx(2 / 3)


def test_f1_zero_precision():
    assert _f1(0.0, 1.0) == 0.0


# ---------------------------------------------------------------------------
# _match — perfect predictions
# ---------------------------------------------------------------------------

def test_match_perfect_single_event():
    gt = [_gt("v.mp4", "entry", 10.0)]
    pred = [_pred("v.mp4", "entry", 10.0)]
    matched, fn, fp = _match(gt, pred, tolerance=5.0)
    assert len(matched) == 1
    assert fn == []
    assert fp == []


def test_match_within_tolerance():
    gt = [_gt("v.mp4", "entry", 10.0)]
    pred = [_pred("v.mp4", "entry", 14.9)]
    matched, fn, fp = _match(gt, pred, tolerance=5.0)
    assert len(matched) == 1


def test_match_outside_tolerance_is_fp_and_fn():
    gt = [_gt("v.mp4", "entry", 10.0)]
    pred = [_pred("v.mp4", "entry", 16.0)]
    matched, fn, fp = _match(gt, pred, tolerance=5.0)
    assert matched == []
    assert len(fn) == 1
    assert len(fp) == 1


def test_match_wrong_event_type_not_matched():
    gt = [_gt("v.mp4", "entry", 10.0)]
    pred = [_pred("v.mp4", "exit", 10.0)]
    matched, fn, fp = _match(gt, pred, tolerance=5.0)
    assert matched == []
    assert len(fn) == 1
    assert len(fp) == 1


def test_match_wrong_video_file_not_matched():
    gt = [_gt("nest_a.mp4", "entry", 10.0)]
    pred = [_pred("nest_b.mp4", "entry", 10.0)]
    matched, fn, fp = _match(gt, pred, tolerance=5.0)
    assert matched == []


def test_match_greedy_nearest_first():
    """The closer prediction is matched; the farther one becomes an FP."""
    gt = [_gt("v.mp4", "entry", 10.0)]
    pred = [
        _pred("v.mp4", "entry", 11.0),  # dist=1.0 — should win
        _pred("v.mp4", "entry", 14.0),  # dist=4.0 — becomes FP
    ]
    matched, fn, fp = _match(gt, pred, tolerance=5.0)
    assert len(matched) == 1
    assert matched[0][1]["timestamp_sec"] == pytest.approx(11.0)
    assert len(fp) == 1


def test_match_each_gt_used_at_most_once():
    """One GT event cannot match two predictions."""
    gt = [_gt("v.mp4", "entry", 10.0)]
    pred = [
        _pred("v.mp4", "entry", 10.0),
        _pred("v.mp4", "entry", 10.5),
    ]
    matched, fn, fp = _match(gt, pred, tolerance=5.0)
    assert len(matched) == 1
    assert len(fp) == 1


def test_match_empty_gt_all_fp():
    pred = [_pred("v.mp4", "entry", 10.0)]
    matched, fn, fp = _match([], pred, tolerance=5.0)
    assert matched == []
    assert fn == []
    assert len(fp) == 1


def test_match_empty_pred_all_fn():
    gt = [_gt("v.mp4", "entry", 10.0)]
    matched, fn, fp = _match(gt, [], tolerance=5.0)
    assert matched == []
    assert len(fn) == 1
    assert fp == []


def test_match_multiple_events_all_matched():
    gt = [
        _gt("v.mp4", "entry", 10.0),
        _gt("v.mp4", "exit", 30.0),
    ]
    pred = [
        _pred("v.mp4", "entry", 10.2),
        _pred("v.mp4", "exit", 30.1),
    ]
    matched, fn, fp = _match(gt, pred, tolerance=5.0)
    assert len(matched) == 2
    assert fn == []
    assert fp == []


# ---------------------------------------------------------------------------
# _load_ground_truth / _load_predictions
# ---------------------------------------------------------------------------

def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_load_ground_truth_parses_valid_csv(tmp_path):
    p = tmp_path / "gt.csv"
    _write_csv(p, [
        {"video_file": "nest.mp4", "event_type": "Entry", "timestamp_sec": "12.5"},
    ], ["video_file", "event_type", "timestamp_sec"])
    rows = _load_ground_truth(p)
    assert len(rows) == 1
    assert rows[0]["event_type"] == "entry"      # lowercased
    assert rows[0]["timestamp_sec"] == pytest.approx(12.5)


def test_load_ground_truth_skips_comment_lines(tmp_path):
    p = tmp_path / "gt.csv"
    content = (
        "# This is a comment\n"
        "video_file,event_type,timestamp_sec\n"
        "# Another comment\n"
        "nest.mp4,entry,5.0\n"
    )
    p.write_text(content)
    rows = _load_ground_truth(p)
    assert len(rows) == 1
    assert rows[0]["timestamp_sec"] == pytest.approx(5.0)


def test_load_ground_truth_skips_bad_timestamp(tmp_path, capsys):
    p = tmp_path / "gt.csv"
    _write_csv(p, [
        {"video_file": "nest.mp4", "event_type": "entry", "timestamp_sec": "bad"},
        {"video_file": "nest.mp4", "event_type": "exit", "timestamp_sec": "20.0"},
    ], ["video_file", "event_type", "timestamp_sec"])
    rows = _load_ground_truth(p)
    assert len(rows) == 1
    assert rows[0]["timestamp_sec"] == pytest.approx(20.0)


def test_load_predictions_parses_valid_csv(tmp_path):
    p = tmp_path / "preds.csv"
    _write_csv(p, [
        {"video_file": "nest.mp4", "event_type": "EXIT", "timestamp_sec": "99.0",
         "frame_id": "2970", "track_id": "2", "confidence": "0.88",
         "clip_path": "", "sex": "", "prey": ""},
    ], ["video_file", "event_type", "timestamp_sec",
        "frame_id", "track_id", "confidence", "clip_path", "sex", "prey"])
    rows = _load_predictions(p)
    assert len(rows) == 1
    assert rows[0]["event_type"] == "exit"
    assert rows[0]["timestamp_sec"] == pytest.approx(99.0)


def test_load_ground_truth_exits_on_missing_columns(tmp_path):
    p = tmp_path / "bad.csv"
    _write_csv(p, [{"video_file": "v.mp4"}], ["video_file"])
    with pytest.raises(SystemExit) as exc:
        _load_ground_truth(p)
    assert exc.value.code == 1

"""Tests for birdlog/roi.py — ROI polygon and ROIStateTracker state machine."""
import pytest
from birdlog.roi import ROI, ROIStateTracker

# Simple 10×10 square centred at (5, 5): corners at (0,0),(10,0),(10,10),(0,10)
SQUARE = [[0, 0], [10, 0], [10, 10], [0, 10]]


# ---------------------------------------------------------------------------
# ROI
# ---------------------------------------------------------------------------

def test_roi_contains_point_inside():
    roi = ROI(SQUARE)
    assert roi.contains((5.0, 5.0)) is True


def test_roi_does_not_contain_point_outside():
    roi = ROI(SQUARE)
    assert roi.contains((15.0, 5.0)) is False


def test_roi_does_not_contain_point_on_boundary():
    roi = ROI(SQUARE)
    # Shapely Polygon.contains() returns False for points exactly on the boundary
    assert roi.contains((0.0, 5.0)) is False


def test_roi_requires_at_least_three_points():
    with pytest.raises(ValueError, match="at least 3 points"):
        ROI([[0, 0], [1, 1]])


def test_roi_exposes_shapely_polygon():
    roi = ROI(SQUARE)
    poly = roi.shapely_polygon
    assert poly is not None
    assert abs(poly.area - 100.0) < 1e-6


# ---------------------------------------------------------------------------
# ROIStateTracker — basic state machine
# ---------------------------------------------------------------------------

def _feed(tracker, track_id, centroid, n):
    """Feed the same centroid n times; return the last event."""
    event = None
    for _ in range(n):
        event = tracker.update(track_id, centroid)
    return event


def test_tracker_returns_none_before_debounce_frames():
    tracker = ROIStateTracker(ROI(SQUARE), debounce_frames=5)
    # Feed only 4 frames — not enough to commit
    events = [tracker.update(1, (5.0, 5.0)) for _ in range(4)]
    assert all(e is None for e in events)


def test_tracker_no_event_on_first_confirmed_state():
    tracker = ROIStateTracker(ROI(SQUARE), debounce_frames=3)
    # 3 frames inside — initialises confirmed state but emits no event
    result = _feed(tracker, 1, (5.0, 5.0), 3)
    assert result is None


def test_tracker_fires_entry_after_outside_to_inside():
    tracker = ROIStateTracker(ROI(SQUARE), debounce_frames=3)
    # Establish "outside" as confirmed state
    _feed(tracker, 1, (50.0, 50.0), 3)
    # Now move inside for debounce_frames frames
    result = _feed(tracker, 1, (5.0, 5.0), 3)
    assert result == "entry"


def test_tracker_fires_exit_after_inside_to_outside():
    tracker = ROIStateTracker(ROI(SQUARE), debounce_frames=3)
    # Establish "inside" as confirmed state
    _feed(tracker, 1, (5.0, 5.0), 3)
    # Now move outside
    result = _feed(tracker, 1, (50.0, 50.0), 3)
    assert result == "exit"


def test_tracker_does_not_repeat_entry_event():
    tracker = ROIStateTracker(ROI(SQUARE), debounce_frames=3)
    _feed(tracker, 1, (50.0, 50.0), 3)   # confirmed outside
    _feed(tracker, 1, (5.0, 5.0), 3)     # entry fired
    # Still inside — no second event
    result = _feed(tracker, 1, (5.0, 5.0), 5)
    assert result is None


def test_tracker_independent_tracks():
    tracker = ROIStateTracker(ROI(SQUARE), debounce_frames=3)
    # Track 1: establish outside, then entry
    _feed(tracker, 1, (50.0, 50.0), 3)
    ev1 = _feed(tracker, 1, (5.0, 5.0), 3)
    # Track 2: starts fresh, only inside frames
    ev2 = _feed(tracker, 2, (5.0, 5.0), 3)
    assert ev1 == "entry"
    assert ev2 is None  # no prior confirmed state for track 2


def test_tracker_remove_track_clears_state():
    tracker = ROIStateTracker(ROI(SQUARE), debounce_frames=3)
    _feed(tracker, 1, (5.0, 5.0), 3)
    tracker.remove_track(1)
    assert 1 not in tracker._history
    assert 1 not in tracker._confirmed


def test_tracker_accepts_raw_coordinate_list():
    # ROIStateTracker accepts raw coordinates directly (convenience form)
    tracker = ROIStateTracker(SQUARE, debounce_frames=3)
    _feed(tracker, 1, (50.0, 50.0), 3)
    result = _feed(tracker, 1, (5.0, 5.0), 3)
    assert result == "entry"


def test_tracker_raises_on_empty_coordinate_list():
    with pytest.raises(ValueError):
        ROIStateTracker([], debounce_frames=3)


def test_tracker_hover_after_prolonged_oscillation():
    tracker = ROIStateTracker(ROI(SQUARE), debounce_frames=3)
    # Establish outside as initial state
    _feed(tracker, 1, (50.0, 50.0), 3)

    # Oscillate just inside / just outside alternately for long enough to trigger hover.
    # fps_estimate=30, threshold = 30*2//3 = 20 oscillation increments.
    hover_seen = False
    for _ in range(200):
        e1 = tracker.update(1, (5.0, 5.0))    # inside
        e2 = tracker.update(1, (50.0, 50.0))  # outside
        e3 = tracker.update(1, (5.0, 5.0))    # inside (non-uniform window)
        for e in (e1, e2, e3):
            if e == "hover":
                hover_seen = True
    assert hover_seen

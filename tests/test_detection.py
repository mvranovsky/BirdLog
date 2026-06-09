"""Tests for birdlog/detector.py — Detection namedtuple and Detector class structure."""
import pytest
from birdlog.detector import Detection, BIRD_CLASS_ID, CAT_CLASS_ID


def test_detection_centroid_centre_of_bbox():
    d = Detection(bbox=(0.0, 0.0, 100.0, 80.0), conf=0.9, track_id=1, class_name="bird")
    assert d.centroid == (50.0, 40.0)


def test_detection_centroid_non_zero_origin():
    d = Detection(bbox=(10.0, 20.0, 30.0, 60.0), conf=0.7, track_id=2, class_name="bird")
    assert d.centroid == (20.0, 40.0)


def test_detection_centroid_fractional():
    d = Detection(bbox=(0.0, 0.0, 1.0, 1.0), conf=0.5, track_id=None, class_name="bird")
    cx, cy = d.centroid
    assert abs(cx - 0.5) < 1e-9
    assert abs(cy - 0.5) < 1e-9


def test_detection_is_a_namedtuple():
    d = Detection(bbox=(0, 0, 10, 10), conf=0.8, track_id=3, class_name="bird")
    assert d.bbox == (0, 0, 10, 10)
    assert d.conf == 0.8
    assert d.track_id == 3
    assert d.class_name == "bird"


def test_detection_is_immutable():
    d = Detection(bbox=(0, 0, 10, 10), conf=0.8, track_id=1, class_name="bird")
    with pytest.raises(AttributeError):
        d.conf = 0.5


def test_detection_supports_index_access():
    d = Detection(bbox=(1, 2, 3, 4), conf=0.6, track_id=7, class_name="bird")
    assert d[0] == (1, 2, 3, 4)  # bbox
    assert d[1] == 0.6           # conf
    assert d[2] == 7             # track_id
    assert d[3] == "bird"        # class_name


def test_detection_none_track_id_allowed():
    d = Detection(bbox=(0, 0, 5, 5), conf=0.55, track_id=None, class_name="bird")
    assert d.track_id is None


def test_bird_class_id_is_14():
    assert BIRD_CLASS_ID == 14


def test_cat_class_id_is_15():
    assert CAT_CLASS_ID == 15


def test_detector_import_error_without_ultralytics(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name in ("ultralytics", "torch"):
            raise ImportError(f"No module named '{name}'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    from birdlog.detector import Detector
    with pytest.raises(ImportError, match="ultralytics and torch are required"):
        Detector("models/yolov8s.pt")

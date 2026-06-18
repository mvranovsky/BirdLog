"""Tests for scripts/process_video.py — load_config and validate_config."""
import textwrap
from pathlib import Path
from unittest.mock import patch

import pytest

from process_video import load_config, validate_config


# ---------------------------------------------------------------------------
# load_config
# ---------------------------------------------------------------------------

def test_load_config_parses_yaml(tmp_path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(textwrap.dedent("""\
        detector:
          weights: models/yolov8s.pt
          conf: 0.55
        roi:
          polygon: [[10, 20], [30, 40]]
    """))
    cfg = load_config(str(cfg_file))
    assert cfg["detector"]["conf"] == 0.55
    assert cfg["roi"]["polygon"] == [[10, 20], [30, 40]]


def test_load_config_returns_empty_dict_for_empty_file(tmp_path):
    cfg_file = tmp_path / "empty.yaml"
    cfg_file.write_text("")
    cfg = load_config(str(cfg_file))
    assert cfg == {}


def test_load_config_returns_nested_dict(tmp_path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("output:\n  dir: output/\n")
    cfg = load_config(str(cfg_file))
    assert cfg["output"]["dir"] == "output/"


# ---------------------------------------------------------------------------
# validate_config
# ---------------------------------------------------------------------------

def test_validate_config_passes_when_polygon_set():
    cfg = {"roi": {"polygon": [[0, 0], [100, 0], [100, 100], [0, 100]]}}
    # Should not raise or exit
    validate_config(cfg)


def test_validate_config_exits_when_polygon_is_empty():
    cfg = {"roi": {"polygon": []}}
    with pytest.raises(SystemExit) as exc_info:
        validate_config(cfg)
    assert exc_info.value.code == 1


def test_validate_config_exits_when_roi_key_missing():
    cfg = {}
    with pytest.raises(SystemExit) as exc_info:
        validate_config(cfg)
    assert exc_info.value.code == 1


def test_validate_config_exits_when_polygon_key_missing():
    cfg = {"roi": {}}
    with pytest.raises(SystemExit) as exc_info:
        validate_config(cfg)
    assert exc_info.value.code == 1


def test_validate_config_prints_helpful_message_on_missing_roi(capsys):
    with pytest.raises(SystemExit):
        validate_config({})
    stderr = capsys.readouterr().err
    assert "setup_roi.py" in stderr

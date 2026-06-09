# Phase 0 Agent Log

## What was done

- Created `data/raw/.gitkeep` — drop zone for ATEAS-exported MP4s
- Created `data/crops/.gitkeep` — auto-populated by Phase 1 crop extraction
- Created `data/labeled/sex/male/.gitkeep`
- Created `data/labeled/sex/female/.gitkeep`
- Created `data/labeled/prey/rodent/.gitkeep`
- Created `data/labeled/prey/insect/.gitkeep`
- Created `data/labeled/prey/bird/.gitkeep`
- Created `data/labeled/prey/lizard/.gitkeep`
- Created `data/labeled/prey/none/.gitkeep`
- Created `data/ground_truth/.gitkeep` — for Phase 1-T hand-labeled CSVs
- Created `documentation/agent_logs/` directory (this file)
- Created `scripts/validate_footage.py` — footage validation script
- Modified `config/default.yaml` — appended `data` and `live` sections

## validate_footage.py — design notes

- `cv2` is imported inside `check_file()` rather than at module top so that `--help` and directory-not-found errors work even in environments where opencv is not yet installed.
- Column widths are computed dynamically from the actual filenames and values so the table stays readable regardless of filename length.
- `frame_count / fps` is used for duration. This is accurate for fixed-fps exports from ATEAS; it would drift on VFR files, but ATEAS exports constant-fps MP4s.
- The script checks `fps <= 0 or frame_count <= 0` as the "empty" condition rather than trying to `read()` a frame, which avoids decoding overhead on large files.
- Exit code 1 is returned when any file has an error, making the script usable as a pre-processing gate in a shell pipeline (`validate_footage.py && process_video.py ...`).

## Config changes

Added two new top-level sections to `config/default.yaml`:

- `data.raw_dir`, `data.crops_dir`, `data.labeled_dir` — so Phase 1+ scripts can read directory paths from config rather than hardcoding them.
- `live.reconnect_attempts`, `live.reconnect_delay_sec` — for the Phase 4 RTSP reconnect loop; added now so the config schema is complete and consistent with PLAN.md.

Existing keys (`detector`, `roi`, `tracking`, `output`) were not touched.

## Blockers / open questions

- The open questions from PLAN.md are still unresolved: brother's 100 frames format (full-frame vs crop, labeled by sex?), exact falcon species, camera resolution/FPS, fixed vs variable ROI angle, RTSP URL.
- `validate_footage.py` uses `cv2.CAP_PROP_FRAME_COUNT` which can be inaccurate for some MP4 containers (depends on the index being present). If durations look wrong, an alternative is to seek to the end: `cap.set(cv2.CAP_PROP_POS_AVI_RATIO, 1)` then read `CAP_PROP_POS_MSEC`. Not done now to keep the script fast on large files.
- No `scripts/__init__.py` exists and none is needed — scripts are run directly, not imported.

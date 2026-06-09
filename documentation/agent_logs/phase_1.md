# Phase 1 Agent Log

## Files modified / created

### Modified
- **`birdlog/detector.py`** — Added `class_name` field to `Detection` namedtuple (was a plain dataclass). Changed `track()` and `detect()` to query both COCO classes 14 (bird) and 15 (cat) as spec requires, then filter to bird-only before returning to the caller. Switched `Detection` from a `@dataclass` to a `namedtuple` subclass with a `.centroid` property.
- **`birdlog/roi.py`** — Added `ROI(polygon_points)` class wrapping Shapely Polygon. Updated `ROIStateTracker` to accept either an `ROI` instance or raw coordinate list. Removed legacy `polygon_coords` keyword argument (pipeline now passes an `ROI` object).
- **`birdlog/clipper.py`** — Changed `extract()` signature from `(video_path, timestamp_sec, output_path)` to `(video_path, start_sec, end_sec, output_path)` per spec, and switched FFmpeg flag from `-t` (duration) to `-to` (absolute end time). Added silent RTSP skip. Added `extract_around()` convenience wrapper used by the pipeline.
- **`birdlog/pipeline.py`** — Changed constructor from `Pipeline(source, config)` to `Pipeline(config)` per spec; `source` is now passed to `run(source, extract_clips)`. Added `_frame_generator(source)` that uses `cap.set(cv2.CAP_PROP_POS_FRAMES, ...)` for file sources. Added wall-clock `datetime.now().timestamp()` for RTSP mode. Fixed clipper call to use `extract_around()`. Added one-line stdout event summary. Updated to construct `ROI` object before passing to `ROIStateTracker`.
- **`birdlog/__init__.py`** — Expanded exports to include `ROI`, `ROIStateTracker`, `Detection`, `Detector`, `Clipper`.
- **`scripts/setup_roi.py`** — Added Enter (key 13) and Escape (key 27) as confirm/cancel keybindings per spec. Original `c` and `q` keys retained as aliases. Updated on-screen instructions.
- **`scripts/process_video.py`** — Updated `Pipeline` construction and `run()` call to match new API.

### Not modified (already correct)
- `birdlog/logger.py` — CSV writer with header-once logic was complete and correct.
- `config/default.yaml` — All required fields present.
- `requirements.txt` — All Phase 1 dependencies listed.

## Design decisions

- **`Detection` as namedtuple subclass**: The spec calls for a `Detection` namedtuple. A subclass of `namedtuple` was used to add the `.centroid` property without breaking the namedtuple interface. All existing pipeline code that accesses `det.track_id`, `det.conf`, `det.bbox`, and `det.centroid` continues to work.
- **`classes=[14, 15]` with bird-only filter**: The spec asks for both classes to be passed to `model.track()` so ByteTrack sees more candidates and maintains IDs under ambiguous lighting, but only class-14 detections are returned to the pipeline. This avoids polluting the ROI state machine with false cat hits.
- **`Clipper.extract()` signature change**: Spec explicitly states `extract(video_path, start_sec, end_sec, output_path)`. The pipeline used a different calling convention, so a thin `extract_around()` wrapper was added to bridge the two without duplication.
- **`_frame_generator` with `cap.set()`**: Using `cap.set(CAP_PROP_POS_FRAMES, frame_id)` is more accurate for sparse frame access in file mode (avoids decode of skipped frames). For RTSP, `set()` is a no-op and frames are read sequentially; non-target frames are discarded in the loop.
- **Wall-clock timestamps for RTSP**: `datetime.now().timestamp()` returns a Unix epoch float, consistent with how a downstream CSV consumer would correlate with real-world time in live mode.
- **`ROI` class**: Spec requires a separate `ROI` class wrapping the Shapely polygon. The pipeline constructs `ROI(polygon_coords)` first, then passes it to `ROIStateTracker`, keeping concerns cleanly separated.

## Known limitations

- **`classes=[14, 15]` cat fallback**: COCO class 15 is "cat", not a bird. In practice it is unlikely to appear in nest footage, but a misidentified bird could theoretically be tracked as class 15 and silently dropped. If this becomes an issue, removing class 15 from the filter is a one-line change in `detector.py`.
- **RTSP timestamp**: The wall-clock timestamp in `pipeline.py` is taken at event confirmation time, not at the frame's actual capture time. For live streams there is no reliable per-frame timestamp from OpenCV, so this is the best available approximation.
- **Frame-skip with `cap.set()`**: For some compressed codecs, seeking to a non-keyframe with `cap.set()` may introduce brief decode overhead or minor timestamp jitter. The `avoid_negative_ts 1` flag in FFmpeg mitigates clip alignment issues that could result.
- **No `iou` field guard in config**: `det_cfg.get("iou", 0.5)` provides a default, but config validation in `process_video.py` does not currently assert all required fields are present. A missing `detector.conf` or `tracking.debounce_frames` will raise a `KeyError` at runtime.
- **Single ROI polygon**: Only one polygon is supported per config. Multi-entrance nests or cameras covering multiple roosts are out of scope for Phase 1.

## Blockers for Phase 1-T

- **No real footage yet**: The ROI polygon in `config/default.yaml` is empty (`[]`). `setup_roi.py` must be run against actual nest footage before `process_video.py` can execute.
- **YOLO weights**: `models/yolov8s.pt` is not present in the repo. `ultralytics` downloads it automatically on first use to `~/.cache/ultralytics/`, but this requires internet access. The configured path `models/yolov8s.pt` is relative; `process_video.py` resolves it to an absolute path from project root, so the weights directory must exist or the download path must be adjusted.
- **Ground-truth CSV**: Phase 1-T (`scripts/evaluate.py`) requires a hand-labeled `data/ground_truth/*.csv`. No footage and no labels exist yet — the evaluation script is planned but not yet implemented.

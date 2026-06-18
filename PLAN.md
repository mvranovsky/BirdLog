# Project Plan — BirdLog
_Last updated: 2026-06-09_

## Goals
- [x] Phase 0 — Data directory setup and footage validation ✓
- [x] Phase 1 — Entry/exit detection pipeline (batch MP4) ✓
- [x] Phase 1-T — Evaluation tooling against ground truth ✓
- [x] Phase 2 — Crop extraction, labeling tool, sex classifier training ✓
- [x] Phase 3 — Prey detector training ✓
- [x] Phase 4 — RTSP live stream with reconnect logic ✓
- [x] Phase 5 — Streamlit UI (event browser, inline clips, daily chart) ✓

## Active Tasks

| # | Task | Status | Assigned | Notes |
|---|------|--------|----------|-------|
| 1 | Phase 0: data dirs + validate_footage.py | done | phase-0-agent | `.gitkeep`, config updated |
| 2 | Phase 1: complete detection pipeline | done | phase-1-agent | detector, roi, clipper, logger, pipeline, scripts |
| 3 | Phase 1-T: evaluate.py + GT template | done | phase-1t-agent | greedy nearest-first matcher, VLC labeling guide |
| 4 | Phase 2: crops + labeling + sex classifier | done | phase-2-agent | MobileNetV3-Small, `--mode sex/prey` interface |
| 5 | Phase 3: prey detector training script | done | phase-3-agent | YOLOv8n, full-image bbox, 50-image guard |
| 6 | Phase 4: RTSP reconnect logic | done | phase-4-agent | consecutive-failure counter, `rtsps://` support |
| 7 | Phase 5: Streamlit UI | done | phase-5-agent | scripts/app.py; event table, inline clips, hourly chart |
| 8 | Add data/prey_dataset/ to .gitignore | done | gitignore-agent | .gitignore created; data/raw, output, runs/ also covered |
| 9 | Fix video_file basename consistency | done | basename-agent | pipeline.py: Path(source).name for files, "stream" for RTSP |

## Blocked

None currently.

## Completed

| Task | Date | Summary |
|------|------|---------|
| Phase 0: data dirs + validate_footage.py | 2026-06-09 | 10 gitkeep dirs, validate_footage.py, config data/live keys |
| Phase 1: complete detection pipeline | 2026-06-09 | Detection namedtuple, ROI class, clipper API fixed, wall-clock RTSP timestamps |
| Phase 1-T: evaluate.py + GT template | 2026-06-09 | Precision/recall/F1, exit-code gate at F1≥0.75, sample CSV with VLC guide |
| Phase 2: crops + labeling + sex classifier | 2026-06-09 | extract_crops.py, label_crops.py (sex+prey modes), train_sex_classifier.py, scikit-learn added |
| Phase 3: prey detector training script | 2026-06-09 | train_prey_detector.py, YOLO dataset builder, mAP reporting |
| Phase 4: RTSP reconnect logic | 2026-06-09 | _frame_generator reconnect loop, _source_is_rtsp helper, rtsps:// support |
| Phase 5: Streamlit UI | 2026-06-09 | scripts/app.py: event table, inline clip player, hourly bar chart; streamlit+pandas added to requirements |
| Add data/prey_dataset/ to .gitignore | 2026-06-09 | .gitignore created; covers prey_dataset, raw/crops/labeled data, output, runs/, models/*.pt |
| Fix video_file basename consistency | 2026-06-09 | pipeline.py stores Path(source).name; RTSP stores "stream"; evaluate.py matching now works |

## Engineer Reports

### Phase 0 — 2026-06-09
Created data directory tree (10 leaf dirs with .gitkeep), scripts/validate_footage.py, appended data/live sections to config/default.yaml. cv2 imported lazily; exit code 1 on any bad file. Blockers: brother's footage format/species/RTSP URL still unknown.

---

### Phase 1 — 2026-06-09
Completed all birdlog/ modules and scripts. Key changes: Detection converted to namedtuple subclass with .centroid; ROI class wrapping Shapely Polygon added; clipper signature changed to (start_sec, end_sec); pipeline constructor/run() API aligned; wall-clock timestamps for RTSP. logger.py and config untouched (already correct). Known limitation: no upper guard on config missing keys.

---

### Phase 1-T — 2026-06-09
Created scripts/evaluate.py (stdlib only, greedy nearest-first matching, exit 1 if F1<0.75) and data/ground_truth/sample_ground_truth.csv with step-by-step VLC instructions. Important: video_file values must match exactly between GT CSV and events.csv — recommend using basename only.

---

### Phase 2 — 2026-06-09
Created extract_crops.py (uses detect() not track(), 10px padding, "notk" sentinel for missing track_id), label_crops.py (--mode sex/prey, labels.json persistence, skipped images reappear), train_sex_classifier.py (MobileNetV3-Small, stratified 80/20, best-ckpt reload for metrics). Added scikit-learn>=1.4.0 to requirements.txt. Headless-server limitation: label_crops.py requires a display (cv2.imshow).

---

### Phase 3 — 2026-06-09
Created scripts/train_prey_detector.py. Builds YOLO dataset at data/prey_dataset/ (wiped+rebuilt each run), per-class 80/20 stratified split, full-image bbox annotation (0.5 0.5 1.0 1.0), trains YOLOv8n, copies best.pt to models/prey_detector.pt, prints mAP. Exits 0 (non-fatal) if total labeled images < 50. data/prey_dataset/ should be .gitignored.

---

### Phase 4 — 2026-06-09
Added reconnect logic to birdlog/pipeline.py _frame_generator only. consecutive_failures counter; reconnect when threshold reached; sleep between attempts; cap.release() before sleep; frame_id monotonically increasing across reconnects; _source_is_rtsp() helper covers both rtsp:// and rtsps://. No upper bound on retry cycles (by design — can add wall-clock deadline later).

---

### Phase 5 (Streamlit UI) — 2026-06-09
Created scripts/app.py (~124 lines). st.set_page_config wide layout. @st.cache_data loads events.csv. Sidebar filters: event_type multiselect, confidence slider, date-range picker (only when video_file contains YYYY-MM-DD). Inline clip player via st.dataframe on_select + st.video (Streamlit 1.35+ API). Hourly bar chart using timestamp_sec % 86400 / 3600, reindexed 0-23. Friendly empty state when CSV missing. Added streamlit>=1.35.0 and pandas>=2.0.0 to requirements.txt. Open: selected row not cleared on filter change — safe but UX could reset session_state.selected_row if desired.

---

### .gitignore — 2026-06-09
Created .gitignore at project root. Covers: data/prey_dataset/, data/raw/, data/crops/, data/labeled/, output/, runs/, wandb/, models/*.pt (with !models/.gitkeep negation), standard Python noise, editor noise. data/ground_truth/ intentionally NOT ignored (reference annotations).

---

### video_file basename fix — 2026-06-09
Changed pipeline.py line 204: video_file=source → video_file="stream" if is_rtsp else Path(source).name. File sources now log basename only (e.g. nest.mp4), matching GT CSV format used by evaluate.py.

---

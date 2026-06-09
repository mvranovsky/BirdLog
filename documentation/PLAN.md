# BirdLog — Comprehensive Project Plan

## Overview

BirdLog is a Python computer vision application that monitors falcon nest camera footage. It automatically detects when a parent bird enters or exits the nest, logs each event with a timestamp, and extracts a short MP4 clip around the event. Later phases add sex identification (male vs female) and prey classification.

**Input:** MP4 video files exported from the Atheas multi-camera system.  
**Output (Phase 1):** `output/events.csv` + short MP4 clips per event in `output/clips/`.

---

## Roadmap

| Phase | Feature | Status |
|---|---|---|
| 1 | Entry/exit detection → CSV log + MP4 clips | In progress |
| 2 | Bird sex identification (male / female) | Planned |
| 3 | Prey type classification | Planned |
| 4 | Streamlit UI + RTSP live stream support | Planned |

---

## Phase 1 — Entry/Exit Detection

### What it does

1. The user defines the **nest entrance ROI** (Region of Interest) as a polygon drawn interactively on the first frame of the video.
2. The pipeline runs **YOLOv8s** (pretrained on COCO) frame-by-frame to detect birds.
3. **ByteTrack** assigns a consistent ID to each bird across frames.
4. A **per-track state machine** checks whether the bird's centroid is inside or outside the ROI polygon. A state change is only confirmed after 5 consecutive agreeing frames (debounce) to avoid false triggers from hovering.
5. On each confirmed `entry` or `exit` event: a row is appended to `output/events.csv` and a clip is extracted with FFmpeg (stream-copy, no re-encode — fast and lossless).

### CLI

```bash
# Step 1 — define nest entrance polygon (one-time per camera angle)
python scripts/setup_roi.py --video nest_footage.mp4

# Step 2 — process video
python scripts/process_video.py --video nest_footage.mp4

# Optional flags
python scripts/process_video.py --video nest_footage.mp4 --no-clips
python scripts/process_video.py --video nest_footage.mp4 --output my_results/
python scripts/process_video.py --video nest_footage.mp4 --config config/custom.yaml
```

### Output CSV schema

| Column | Description |
|---|---|
| `video_file` | Source video path |
| `event_type` | `entry` or `exit` |
| `timestamp_sec` | Seconds into the video |
| `frame_id` | Exact frame number |
| `track_id` | ByteTrack bird ID |
| `confidence` | YOLO detection confidence (0–1) |
| `clip_path` | Path to extracted MP4 clip |
| `sex` | *(empty in Phase 1, filled in Phase 2)* |
| `prey` | *(empty in Phase 1, filled in Phase 3)* |

### Clip naming

`{video_stem}_{event_type}_{timestamp_sec}s.mp4`  
Example: `nest_cam1_entry_342.5s.mp4`

Default clip window: **5 seconds before** the event, **10 seconds after**.  
Configurable in `config/default.yaml`.

---

## Phase 2 — Sex Identification

### Species context

**Common Kestrel (Falco tinnunculus)** — the primary target species.
- **Male:** grey head, grey rump, grey tail with a single black terminal band, rufous back.
- **Female:** rufous/brown overall, heavily barred brown tail, no grey.
- Color difference is strong and reliable → color-based ML classification is feasible.

**Peregrine Falcon (Falco peregrinus)** — secondary target.
- Both sexes have slate-blue backs and dark "moustache" markings.
- Females are 15–25% larger (reverse sexual size dimorphism), but color is not reliable.
- Sex ID for peregrines requires size estimation or a trained classifier — harder, addressed later.

### Approach

A **MobileNetV3-Small** binary classifier (male / female) fine-tuned on cropped bird images.

- **Why MobileNetV3-Small:** ~2.5M parameters, fast on CPU (~20 ms/image) and GPU (~5 ms), easy to fine-tune from ImageNet weights.
- **Input:** bird bounding-box crop extracted at each entry/exit event frame.
- **Fine-tuning strategy:** freeze the first 10 layers, retrain the last 4 layers + classification head.
- **Target accuracy:** >80% on held-out local footage.

### Training data

#### Brother's 100 labeled frames (primary source)
These are the most valuable data because they come from the **exact camera, angle, and lighting** conditions the pipeline will run on. Even 100 frames from the real setup outperform thousands of generic internet photos for this task.

**What to do with them:**
- If labeled by sex (e.g. `male_001.jpg`): use directly as training/validation split.
- If unlabeled: run `scripts/label_crops.py` (see Phase 2 implementation) to tag them in a single sitting — press `m` for male, `f` for female, `s` to skip.
- With augmentation (horizontal flip, ±15° rotation, ±20% brightness): ~100 frames → ~600 effective training samples. Sufficient for a first model.

**If frames are full-frame (not cropped):** run `scripts/extract_crops.py` to auto-crop the bird region using YOLO, then label the crops.

#### Supplementary sources
| Source | Species | Notes |
|---|---|---|
| iNaturalist | Falco tinnunculus | Filter: `quality_grade=research`, CC-BY-SA. Rich metadata. |
| GBIF | Falco sp. | Museum + citizen-science photos. Often higher quality. |
| Kaggle "Bird Species" datasets | Various | Limited falcon representation; useful for augmentation. |

Recommended: download ~300–500 additional iNaturalist kestrel photos (male/female tagged in observations) to supplement the brother's frames.

---

## Phase 3 — Prey Classification

Falcons bring prey to the nest in their beak or talons. Common prey categories for Central European falcons:

| Category | Species context |
|---|---|
| Rodent / vole | Kestrel (primary prey) |
| Large insect | Kestrel, Hobby |
| Small bird | Peregrine, Hobby |
| Lizard | Kestrel (less common) |
| Nothing (no prey) | All — return without prey is common |

### Approach

- At each `entry` event, crop the bird's beak/talon region from the bounding box.
- Run a fine-tuned **YOLOv8n** (nano — fast, small) object detector trained on labeled prey crops.
- Training data: manually label prey from extracted entry clips. Expected dataset size needed: 300–500 labeled instances per class.
- This phase requires the most manual annotation work and is the hardest technically.

---

## Phase 4 — UI + Live Stream

**Streamlit dashboard:**
- Browse event table with sortable columns (timestamp, event type, sex, prey).
- Click a row to play the corresponding clip inline.
- Daily summary chart: entries/exits per hour.

**RTSP live stream:**
- The `Pipeline` class already accepts an RTSP URL as the `source` parameter.
- The `_frame_generator` uses `cv2.VideoCapture(source)` which handles both files and streams.
- Clip extraction is skipped for live streams (no seekable source file).
- Requires: reconnect logic on stream drop, wall-clock timestamps instead of frame/FPS.

---

## Architecture

```
BirdLog/
├── birdlog/
│   ├── detector.py     YOLOv8 wrapper — detect() and track() methods
│   ├── roi.py          ROI polygon + per-track entry/exit state machine (debounced)
│   ├── clipper.py      FFmpeg stream-copy clip extraction
│   ├── logger.py       CSV event writer (append-safe, header once)
│   └── pipeline.py     Main loop — ties detector → ROI → clipper → logger
├── scripts/
│   ├── setup_roi.py    Interactive OpenCV polygon ROI selector
│   └── process_video.py  CLI entry point
├── config/
│   └── default.yaml    All thresholds, model paths, clip window, ROI coords
├── models/             Downloaded YOLO weights, fine-tuned classifier weights
├── output/
│   ├── events.csv      Cumulative event log (appended per run)
│   └── clips/          Extracted MP4 clips
└── documentation/
    └── PLAN.md         This file
```

### Data flow (Phase 1)

```
MP4 file
  └─► cv2.VideoCapture (frame generator, every 3rd frame)
        └─► YOLOv8s.track() → [Detection(bbox, conf, track_id)]
              └─► ROIStateTracker.update(track_id, centroid)
                    └─► event: "entry" / "exit" / "hover" / None
                          ├─► EventLogger.log() → events.csv row
                          └─► Clipper.extract() → clips/{name}.mp4
```

---

## Key Configuration Parameters

All in `config/default.yaml`:

| Parameter | Default | Notes |
|---|---|---|
| `detector.weights` | `models/yolov8s.pt` | Downloaded automatically by ultralytics on first run |
| `detector.conf` | `0.55` | Slightly above default (0.25) to reduce foliage/shadow FPs |
| `detector.frame_skip` | `3` | Process every 3rd frame; ~66% compute saving |
| `tracking.debounce_frames` | `5` | ~0.17 sec at 30 fps; increase if seeing jitter |
| `output.clip_before_sec` | `5` | Seconds before event in each clip |
| `output.clip_after_sec` | `10` | Seconds after event in each clip |
| `roi.polygon` | `[]` | Set by `setup_roi.py` |

---

## Dependencies & Installation

```bash
# 1. PyTorch (with CUDA if NVIDIA GPU present)
pip install torch torchvision

# 2. Everything else
pip install -r requirements.txt
```

**requirements.txt:**
```
torch>=2.3.0
torchvision>=0.18.0
ultralytics>=8.2.0
opencv-python-headless>=4.8.0
numpy>=1.24.0
shapely>=2.0.0
pyyaml>=6.0
pillow>=10.0.0
```

YOLOv8s weights (`yolov8s.pt`) are downloaded automatically by `ultralytics` on first use and cached in `~/.cache/ultralytics/`.

---

## Training Data Notes (Running Log)

| Date | Source | Count | Type | Notes |
|---|---|---|---|---|
| 2026-06-05 | Brother's manual captures | ~100 frames | Entry/exit frames from Atheas export | Format and labels TBD — full frame or crop? labeled by sex? |

*Update this table as more data is collected.*

---

## Open Questions

- [ ] Are the brother's 100 frames full-frame or already cropped to the bird?
- [ ] Are they labeled by sex (male/female) in any way (filename, folder)?
- [ ] What exact falcon species is in the nest? (Kestrel vs Peregrine affects Phase 2 approach.)
- [ ] What resolution and FPS does the Atheas system export at?
- [ ] Is the camera angle fixed, or does it change between sessions? (Affects whether one ROI config covers all videos.)

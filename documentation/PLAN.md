# BirdLog — Comprehensive Project Plan

## Overview

BirdLog is a Python computer vision application that monitors falcon nest camera footage. It automatically detects when a parent bird enters or exits the nest, logs each event with a timestamp, and extracts a short MP4 clip around the event. Later phases add sex identification (male vs female) and prey classification.

**Input:** MP4 video files exported from the ATEAS multi-camera system (batch mode) or a direct RTSP URL from the nest camera (live mode).  
**Output (Phase 1):** `output/events.csv` + short MP4 clips per event in `output/clips/`.

---

## Roadmap

| Phase | Feature | Status |
|---|---|---|
| 0 | Footage extraction setup — data directory layout, footage validation script | Planned |
| 1 | Entry/exit detection → CSV log + MP4 clips (batch MP4) | In progress |
| 1-T | Testing & evaluation — evaluate Phase 1 on extracted footage, precision/recall report | Planned |
| 2 | Bird sex identification — crop extraction, labeling, MobileNetV3 training, validation | Planned |
| 3 | Prey type classification — crop extraction, labeling, YOLOv8n training, validation | Planned |
| 4 | RTSP live stream — direct camera access, reconnect logic, wall-clock timestamps | Planned |
| 5 | Streamlit UI — event browser, inline clip playback, daily summary chart | Planned |

---

## Phase 0 — Footage Extraction Setup

### Goal

The brother exports MP4 files from the ATEAS client UI. Phase 0 sets up the directory layout BirdLog expects, documents the export procedure, and provides a validation script that checks exported files before processing.

### ATEAS export procedure (done manually by the brother)

1. Open the ATEAS client.
2. Select the nest camera channel.
3. Go to the recording archive, choose a time range (aim for 2–4 hour blocks).
4. Export → MP4. Save into `data/raw/`.
5. Repeat for as many hours of footage as needed.

### Directory layout

```
BirdLog/
└── data/
    ├── raw/           Drop exported MP4s here
    ├── crops/         Auto-populated by Phase 1 — bird bounding-box crops
    └── labeled/
        ├── sex/       Labeled crops for Phase 2 (male/ and female/ subdirs)
        └── prey/      Labeled crops for Phase 3 (rodent/, insect/, bird/, none/ subdirs)
```

### `scripts/validate_footage.py`

Scans `data/raw/`, opens each MP4 with OpenCV, and prints a summary table:

| File | Duration | Resolution | FPS | Status |
|---|---|---|---|---|
| nest_2026-06-01_10h.mp4 | 2h 14m | 1920×1080 | 25 | OK |
| nest_2026-06-01_12h.mp4 | 0h 00m | — | — | ERROR: empty |

Exits with a non-zero code if any file fails to open, so it can be used as a pre-processing gate.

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
python scripts/setup_roi.py --video data/raw/nest_footage.mp4

# Step 2 — process video
python scripts/process_video.py --video data/raw/nest_footage.mp4

# Optional flags
python scripts/process_video.py --video data/raw/nest_footage.mp4 --no-clips
python scripts/process_video.py --video data/raw/nest_footage.mp4 --output my_results/
python scripts/process_video.py --video data/raw/nest_footage.mp4 --config config/custom.yaml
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

## Phase 1-T — Testing & Evaluation

### Goal

Verify that Phase 1 correctly detects entries and exits on real footage before building Phase 2 on top of it. Produces a precision/recall report and a clip-level diff of missed or false events.

### Ground truth format

A simple hand-labeled CSV placed in `data/ground_truth/`:

```
video_file,event_type,timestamp_sec
nest_2026-06-01_10h.mp4,entry,312.5
nest_2026-06-01_10h.mp4,exit,384.0
...
```

Created by scrubbing through a video and manually noting each entry/exit (can be done in VLC with timestamp display).

### `scripts/evaluate.py`

```bash
python scripts/evaluate.py \
    --ground-truth data/ground_truth/nest_2026-06-01_10h.csv \
    --predictions output/events.csv \
    --tolerance 5.0   # seconds — a prediction within ±5s of a GT event counts as a match
```

Prints:

```
Precision: 0.87   (13 of 15 predicted events matched a GT event)
Recall:    0.81   (13 of 16 GT events were detected)
F1:        0.84

Missed events (3):
  entry @ 1842.0s
  exit  @ 2103.5s
  entry @ 5412.0s

False positives (2):
  entry @ 920.5s
  exit  @ 3301.0s
```

Tolerance is configurable because timestamp alignment between ATEAS export and BirdLog's frame counter may have minor drift.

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

### Learning pipeline

1. **Crop extraction** — `scripts/extract_crops.py` re-runs YOLO over Phase 1 event clips and saves bounding-box crops to `data/crops/`.
2. **Labeling** — `scripts/label_crops.py`: display each crop, press `m` (male), `f` (female), `s` (skip). Writes labels to `data/labeled/sex/male/` and `data/labeled/sex/female/`.
3. **Training** — `scripts/train_sex_classifier.py`: fine-tunes MobileNetV3-Small on labeled crops. Saves best checkpoint to `models/sex_classifier.pt`.
4. **Validation** — prints accuracy, confusion matrix, and per-class F1 on held-out crops (20% split).

### Model

**MobileNetV3-Small** binary classifier (male / female) fine-tuned from ImageNet weights.
- ~2.5M parameters, fast on CPU (~20 ms/image) and GPU (~5 ms).
- Freeze first 10 layers, retrain last 4 layers + classification head.
- Target accuracy: >80% on held-out local footage.
- With augmentation (horizontal flip, ±15° rotation, ±20% brightness): ~100 frames → ~600 effective training samples.

### Supplementary data sources

| Source | Species | Notes |
|---|---|---|
| iNaturalist | Falco tinnunculus | Filter: `quality_grade=research`, CC-BY-SA |
| GBIF | Falco sp. | Museum + citizen-science photos |
| Kaggle "Bird Species" datasets | Various | Limited falcon representation |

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

### Learning pipeline

Same structure as Phase 2:
1. Crop beak/talon region from entry event frames.
2. Label with `scripts/label_crops.py` (keys: `r` rodent, `i` insect, `b` bird, `l` lizard, `n` none, `s` skip).
3. Train fine-tuned **YOLOv8n** (nano) object detector on labeled prey crops.
4. Validate with mAP on held-out instances.

Dataset size needed: ~300–500 labeled instances per class. This is the most annotation-heavy phase.

---

## Phase 4 — RTSP Live Stream

### Direct camera access (no ATEAS required)

BirdLog connects directly to the nest camera's RTSP URL, bypassing ATEAS entirely:

```bash
python scripts/process_video.py --video rtsp://<username>:<password>@<camera-ip>:554/<stream-path>
```

The `_frame_generator` already uses `cv2.VideoCapture(source)` which handles both file paths and RTSP URLs transparently.

### Getting the RTSP URL

Two options:
- **Camera web interface**: open `http://<camera-ip>/` and find the RTSP address in the streaming settings.
- **ONVIF discovery**: run `python-onvif-zeep` against the camera IP to enumerate stream profiles automatically.

### Live-mode specific changes

| Concern | Solution |
|---|---|
| Stream drops | Reconnect loop: if `cap.read()` fails N consecutive times, re-call `cv2.VideoCapture(url)` |
| Timestamps | Use `datetime.now()` wall-clock instead of `frame_id / fps` |
| Clip extraction | Skipped — no seekable source file. Events logged to CSV only |
| ROI config | Same `config/default.yaml` polygon, set once with `setup_roi.py` on a snapshot |

---

## Phase 5 — Streamlit UI

**Dashboard features:**
- Browse event table with sortable columns (timestamp, event type, sex, prey).
- Click a row to play the corresponding clip inline.
- Daily summary chart: entries/exits per hour.
- Toggle between batch (CSV file) and live (RTSP poll) modes.

---

## Architecture

```
BirdLog/
├── birdlog/
│   ├── detector.py          YOLOv8 wrapper — detect() and track() methods
│   ├── roi.py               ROI polygon + per-track entry/exit state machine (debounced)
│   ├── clipper.py           FFmpeg stream-copy clip extraction
│   ├── logger.py            CSV event writer (append-safe, header once)
│   └── pipeline.py          Main loop — ties detector → ROI → clipper → logger
├── scripts/
│   ├── setup_roi.py         Interactive OpenCV polygon ROI selector
│   ├── process_video.py     CLI entry point (file or RTSP URL)
│   ├── validate_footage.py  Phase 0 — check exported MP4s before processing
│   ├── evaluate.py          Phase 1-T — precision/recall against ground truth CSV
│   ├── extract_crops.py     Phase 2/3 — extract bird crops from event clips
│   ├── label_crops.py       Phase 2/3 — interactive keypress labeling tool
│   ├── train_sex_classifier.py   Phase 2 — MobileNetV3-Small fine-tuning
│   └── train_prey_detector.py    Phase 3 — YOLOv8n fine-tuning
├── data/
│   ├── raw/                 Exported MP4s from ATEAS (input)
│   ├── crops/               Auto-extracted bird bounding-box crops
│   └── labeled/
│       ├── sex/             male/ and female/ subdirectories
│       └── prey/            rodent/, insect/, bird/, lizard/, none/
├── config/
│   └── default.yaml         All thresholds, model paths, clip window, ROI coords
├── models/                  YOLO weights, sex classifier checkpoint, prey detector
├── output/
│   ├── events.csv           Cumulative event log (appended per run)
│   └── clips/               Extracted MP4 clips
└── documentation/
    ├── PLAN.md              This file
    └── ATEAS_INTEGRATION.md ATEAS research report (optional TCP event push for Phase 4+)
```

### Data flow

```
MP4 file  —or—  rtsp://<camera-ip>/stream
  └─► cv2.VideoCapture (frame generator, every 3rd frame)
        └─► YOLOv8s.track() → [Detection(bbox, conf, track_id)]
              └─► ROIStateTracker.update(track_id, centroid)
                    └─► event: "entry" / "exit" / "hover" / None
                          ├─► EventLogger.log() → events.csv row
                          └─► Clipper.extract() → clips/{name}.mp4  (file mode only)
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
| `data.raw_dir` | `data/raw` | Where the brother drops ATEAS exports |
| `data.crops_dir` | `data/crops` | Auto-extracted bird crops |
| `data.labeled_dir` | `data/labeled` | Labeled crops for training |
| `live.reconnect_attempts` | `5` | How many failed reads before reconnecting RTSP |
| `live.reconnect_delay_sec` | `3` | Seconds to wait between reconnect attempts |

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
| 2026-06-05 | Brother's manual captures | ~100 frames | Entry/exit frames from ATEAS export | Format and labels TBD — full frame or crop? labeled by sex? |

*Update this table as more data is collected.*

---

## Open Questions

- [ ] Are the brother's 100 frames full-frame or already cropped to the bird?
- [ ] Are they labeled by sex (male/female) in any way (filename, folder)?
- [ ] What exact falcon species is in the nest? (Kestrel vs Peregrine affects Phase 2 approach.)
- [ ] What resolution and FPS does the ATEAS system export at?
- [ ] Is the camera angle fixed, or does it change between sessions? (Affects whether one ROI config covers all videos.)
- [ ] What is the camera's RTSP URL? (Needed for Phase 4.)

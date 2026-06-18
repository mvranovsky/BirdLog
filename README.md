# BirdLog

Falcon nest-camera monitoring pipeline. Detects bird entry/exit events in recorded MP4s or a live RTSP stream using YOLOv8 + ByteTrack, saves event logs and short video clips, and provides a Streamlit UI for reviewing results.

---

## Requirements

- Python 3.10+
- FFmpeg (must be on `PATH`)
- CUDA-capable GPU recommended (NVIDIA; runs on CPU but slowly)

---

## Installation

### 1. Clone and enter the repo

```bash
git clone https://github.com/mvranovsky/BirdLog.git
cd BirdLog
```

### 2. Create a virtual environment

**Linux / macOS**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install PyTorch with CUDA (skip if CPU-only)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

Replace `cu121` with the version matching your installed CUDA toolkit (`cu118`, `cu124`, etc.).  
Check your CUDA version with `nvidia-smi`.

### 4. Install remaining dependencies

```bash
pip install -r requirements.txt
```

---

## Windows setup

The codebase is fully cross-platform (all paths use `pathlib`, no shell=True subprocess calls). Two extra steps are needed on Windows:

### FFmpeg

FFmpeg is not included with Windows. Install it with **winget** (Windows 11 / updated Win 10):

```powershell
winget install Gyan.FFmpeg
```

Or with **Chocolatey**:

```powershell
choco install ffmpeg
```

Then open a new terminal and confirm it works:

```powershell
ffmpeg -version
```

### OpenCV (labeling tool only)

`requirements.txt` installs `opencv-python-headless`, which is enough for all pipeline scripts. If you want to use the interactive labeling tool (`scripts/label_crops.py`), swap it for the full build that includes GUI support:

```powershell
pip uninstall opencv-python-headless
pip install opencv-python
```

### VSCode (recommended on Windows)

1. Open the project folder in VSCode.
2. Install the **Python** extension (ms-python.python).
3. Press `Ctrl+Shift+P` → **Python: Select Interpreter** → choose the `.venv` you created above.
4. Open an integrated terminal (`Ctrl+\``) — it will activate the venv automatically.

---

## Quick start

### Step 1 — Define the nest entrance region (ROI)

Run this once per camera angle. Click to draw a polygon around the nest hole, press Enter to save.

```bash
python scripts/setup_roi.py --video data/raw/nest.mp4
```

The polygon is written to `config/default.yaml`.

### Step 2 — Validate your footage

```bash
python scripts/validate_footage.py --dir data/raw/
```

### Step 3 — Process a video

```bash
python scripts/process_video.py --video data/raw/nest.mp4
```

Results are written to `output/`:
- `output/events.csv` — timestamped entry/exit log
- `output/clips/` — short MP4 clips around each event

To skip clip extraction (faster):

```bash
python scripts/process_video.py --video data/raw/nest.mp4 --no-clips
```

### Step 4 — Live RTSP stream

```bash
python scripts/process_video.py --video rtsp://192.168.1.10:554/stream
```

The pipeline reconnects automatically on connection loss.

### Step 5 — Review events in the UI

```bash
streamlit run scripts/app.py
```

Opens a browser tab with an event table, inline clip player, and hourly activity chart.

---

## Evaluation (accuracy against ground truth)

Label a sample of events manually in `data/ground_truth/sample_ground_truth.csv` (see the file for the VLC labeling guide), then run:

```bash
python scripts/evaluate.py data/ground_truth/sample_ground_truth.csv output/events.csv
```

Exits with code 1 if F1 < 0.75.

---

## Classifier training

### Sex classifier (Phase 2)

```bash
# Extract crops from events
python scripts/extract_crops.py

# Label crops interactively (requires display / opencv-python on Windows)
python scripts/label_crops.py --mode sex --crops-dir data/crops --out-dir data/labeled/sex

# Train MobileNetV3-Small
python scripts/train_sex_classifier.py
```

### Prey detector (Phase 3)

```bash
python scripts/label_crops.py --mode prey --crops-dir data/crops --out-dir data/labeled/prey
python scripts/train_prey_detector.py
```

Trained weights are saved to `models/`.

---

## Running tests

```bash
python -m pytest tests/ -q       # 67 tests, all should pass
```

---

## Project structure

```
birdlog/          # core library (detector, tracker, clipper, logger, pipeline, ROI)
scripts/          # runnable entry points
config/           # default.yaml (edit ROI polygon here)
data/
  raw/            # place your MP4 files here
  ground_truth/   # hand-labeled CSVs for evaluation
  crops/          # auto-extracted crop images
  labeled/        # labeled crops for training
models/           # trained .pt weights (not committed)
output/           # events.csv and clips/ (not committed)
tests/            # pytest suite
```

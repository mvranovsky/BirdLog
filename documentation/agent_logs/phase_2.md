# Phase 2 Agent Log

## Files created

| File | Purpose |
|---|---|
| `scripts/extract_crops.py` | Re-runs YOLO detect() on Phase 1 event clips; saves padded JPEG crops |
| `scripts/label_crops.py` | Interactive OpenCV keypress labeling tool; supports `--mode sex` and `--mode prey` |
| `scripts/train_sex_classifier.py` | Fine-tunes MobileNetV3-Small for male/female classification |
| `documentation/agent_logs/phase_2.md` | This log |

---

## extract_crops.py design

- Uses `Detector.detect()` (not `.track()`) — tracking is unnecessary when scanning clips for crops; using plain detection avoids resetting ByteTrack state across independent clips.
- Samples every N-th frame (`--frame-skip`, default 5).  At 25 fps over a 15-second clip that yields ~60 candidate frames per clip.
- Padding: 10 px on all sides, clamped to frame dims.
- Output filename: `{clip_stem}_f{frame_id}_{track_id}.jpg`.  When `detect()` returns `track_id=None` (as expected), the sentinel string `"notk"` is substituted so filenames remain valid.
- Config path, clips dir, and crops dir are all resolved relative to project root when given as relative paths — same convention as `process_video.py`.

---

## label_crops.py design — Phase 3 reuses this: document the --mode interface clearly

### --mode interface

`--mode` accepts exactly two values: `sex` and `prey`.  The entire difference between the two modes is which key→label mapping is active and which subdirectories are created under `--out-dir`.  No code changes are needed to add Phase 3 labeling — just invoke with `--mode prey`.

```
python scripts/label_crops.py --mode sex   --crops-dir data/crops --out-dir data/labeled/sex
python scripts/label_crops.py --mode prey  --crops-dir data/crops --out-dir data/labeled/prey
```

Key bindings — sex mode:

| Key | Label |
|---|---|
| m | male |
| f | female |
| s | skip |
| q / ESC | quit |

Key bindings — prey mode:

| Key | Label |
|---|---|
| r | rodent |
| i | insect |
| b | bird |
| l | lizard |
| n | none |
| s | skip |
| q / ESC | quit |

### Persistence

`labels.json` lives in `--out-dir` and maps filename → label string.  On startup all filenames present in `labels.json` are excluded from the pending list, so the session resumes exactly where it left off.  Skipped images are NOT written to `labels.json`; they reappear on the next run so the user can reconsider.

### Labeled copies

Each accepted image is copied (not moved) with `shutil.copy2()` into `out-dir/<label>/`.  The original crop in `data/crops/` is preserved so both modes can label the same crop independently.

### Progress display

A status line is reprinted in-place with `\r` so the terminal does not scroll.  On quit or window close the final `labels.json` is always written inside a `finally` block to guarantee persistence even on unexpected errors.

---

## train_sex_classifier.py design notes

### Model freezing strategy

`model.features` on `mobilenet_v3_small` is a Sequential of 13 blocks (indices 0–12).  The last 4 blocks (indices 9–12) are unfrozen together with the classifier head.  All other parameters stay frozen.  This matches the plan's "freeze first 10 layers, retrain last 4 layers + classification head" wording.

### Augmentation

Train pipeline: `RandomResizedCrop(224, scale=0.8–1.0)` + `RandomHorizontalFlip` + `RandomRotation(±15°)` + `ColorJitter(brightness/contrast ±0.2)` + ImageNet normalisation.  Val pipeline: `Resize(256)` + `CenterCrop(224)` + normalisation.  No vertical flip (birds are always upright in nest footage).

### Stratified split

Uses `sklearn.model_selection.train_test_split` with `stratify=labels`.  Both classes must have at least 1 sample in the val set; the script exits with code 1 if the dataset is too small (< 4 total samples).

### Empty-data guard

If either `male/` or `female/` contains zero images the script prints a friendly message ("Label more crops with: ...") and exits with code **0** (not 1) so that automated pipelines treat it as a non-fatal no-op rather than an error.

### Checkpoint

Best-val-accuracy epoch is saved with `torch.save(model.state_dict(), ...)`.  At the end the checkpoint is reloaded to compute confusion matrix and F1 on the same val split, so metrics always reflect the best — not the last — epoch.

### Dependencies added by Phase 2

`scikit-learn` is required by `train_sex_classifier.py` for stratified splitting and metrics.  It is not in the current `requirements.txt` and should be added:

```
scikit-learn>=1.4.0
```

---

## Blockers for Phase 3

- **No labeled data yet** — `train_sex_classifier.py` will exit 0 gracefully until `data/labeled/sex/male/` and `data/labeled/sex/female/` contain images.  Phase 3 (`train_prey_detector.py`) has the same dependency on `data/labeled/prey/`.
- **`scikit-learn` not in requirements.txt** — must be added before `train_sex_classifier.py` can run.
- **OpenCV display requires a desktop/X session** — `label_crops.py` uses `cv2.imshow()`.  On a headless server it will crash at `namedWindow()`.  If labeling needs to happen headlessly, a web-based annotation tool (Label Studio, etc.) should be used instead and the `labels.json` schema documented here can still be used as the output format.
- **Phase 3 script not yet written** — `scripts/train_prey_detector.py` (YOLOv8n fine-tuning for prey detection) is out of scope for Phase 2 but is the immediate next deliverable.  `label_crops.py --mode prey` is already functional and ready for Phase 3 annotation.
- **Crop quality depends on Phase 1 ROI** — `extract_crops.py` will produce many redundant or partial crops until the ROI polygon is configured and real event clips exist.  Running it without clips simply prints "No *.mp4 files found" and exits cleanly.

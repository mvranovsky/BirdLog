# Phase 3 Agent Log

## Files created / modified

| File | Action | Purpose |
|---|---|---|
| `scripts/train_prey_detector.py` | Created | YOLOv8n fine-tuning script for 5-class prey detection |
| `documentation/agent_logs/phase_3.md` | Created | This log |

No existing files were modified.  `requirements.txt` already contains
`ultralytics>=8.2.0` and `scikit-learn>=1.4.0` (added by Phase 2) — no new
dependencies needed.

---

## Dataset construction notes

### Class layout

Five classes with fixed IDs:

| ID | Class |
|---|---|
| 0 | rodent |
| 1 | insect |
| 2 | bird |
| 3 | lizard |
| 4 | none |

### Directory tree built at `data/prey_dataset/`

```
data/prey_dataset/
├── images/
│   ├── train/    (80 % of each class, copied from data/labeled/prey/<class>/)
│   └── val/      (20 % of each class)
├── labels/
│   ├── train/    (one .txt per image — full-image bbox annotation)
│   └── val/
└── dataset.yaml  (YOLO config: path, train, val, nc=5, names=[...])
```

### Stratified per-class split

`random.seed(42)` ensures reproducible splits.  Each class is shuffled
independently and split 80/20.  For very small classes (< 5 images) the
implementation still guarantees at least one image in each split to avoid
YOLO crashing on an empty validation set.

### Image copying vs. symlinking

Images are copied (not symlinked) with `shutil.copy2()` so the dataset
directory is self-contained and portable.  The source crops in
`data/labeled/prey/` are preserved unchanged.

### Rebuilding on each run

The entire `data/prey_dataset/` directory is removed and recreated on every
run.  This avoids stale data from previous labeling sessions contaminating
the split.

---

## Why full-image bbox for crop-based training

The crops produced by `label_crops.py` are already tightly zoomed around the
prey item (inherited from the bounding-box output of Phase 1's YOLO detector).
There is no sub-image localisation left to perform: the object of interest
fills (or nearly fills) the whole crop.

Using a full-image annotation (`{class_id} 0.5 0.5 1.0 1.0`) means:

1. **No manual bbox drawing required.** The labeler only assigns a class key
   (`r/i/b/l/n`) — no coordinate input needed.  This matches how
   `label_crops.py --mode prey` already works.

2. **YOLO still learns correct classification.** During training YOLO sees the
   crop as a single-object image and learns which visual features correspond to
   each prey class.

3. **At inference time** `train_prey_detector.py`-trained weights are applied
   to crops extracted from new footage, not to full frames.  The detector
   therefore only needs to confirm the prey class, not re-locate it.

If future data collection includes full-frame images where prey is a small
sub-region, the labeling pipeline would need an interactive bbox tool; but for
the current crop-based workflow this approach is correct and practical.

---

## Blockers / open questions

- **No labeled data yet.** `train_prey_detector.py` will print a clear message
  and exit 0 (non-fatal) until `data/labeled/prey/` contains at least 50
  images across all classes.  This is expected — labeling via
  `scripts/label_crops.py --mode prey` must happen first.

- **300–500 images per class target.** The plan calls for this volume.
  The minimum guard (50 total) allows early smoke-testing of the pipeline with
  a small sample.

- **`none` class strategy.** Crops from exit events (bird leaving without prey)
  are the natural source for the `none` class.  These are abundant and easy to
  collect but must be sampled to avoid severe class imbalance.

- **Class imbalance.** Rodents will likely dominate for Kestrel footage; insects
  and lizards may be rare.  If imbalance is severe, consider YOLO's built-in
  `cls` loss weight or oversampling rare classes before Phase 3-T evaluation.

- **`data/prey_dataset/` is ephemeral.** It is regenerated every run and should
  be added to `.gitignore` to avoid committing large binary copies of the
  labeled images.

- **Ultralytics `results.results_dict` API.** The mAP extraction at the end of
  `train_prey_detector.py` uses `results.results_dict`, which is available in
  `ultralytics >= 8.2.0`.  If the installed version is older the script falls
  back gracefully with a warning.

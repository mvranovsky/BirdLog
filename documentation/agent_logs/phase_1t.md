# Phase 1-T Agent Log

## Files created

| Path | Purpose |
|---|---|
| `scripts/evaluate.py` | CLI evaluation tool — precision / recall / F1 against ground truth |
| `data/ground_truth/sample_ground_truth.csv` | Template for the brother to fill in; contains 4 obviously fake placeholder rows |

---

## Matching algorithm notes

The matcher uses a **greedy nearest-first** strategy:

1. All (GT, prediction) pairs that share the same `video_file` and `event_type` and
   whose timestamps differ by at most `--tolerance` seconds are collected as
   *candidates*, together with their distance (|GT_ts − pred_ts|).
2. Candidates are sorted by distance ascending.
3. Candidates are consumed one by one; a pair is accepted only if neither its GT
   index nor its prediction index has already been used in a previous match.

This is equivalent to a greedy minimum-distance matching without the full overhead
of the Hungarian algorithm, and is good enough for the sparse event counts expected
(typically tens of events per hour of footage, not thousands).

**Why greedy is sufficient here:**  
Each event happens at a distinct moment and the tolerance window (5 s) is small
relative to inter-event gaps (typically minutes). Ties — two predictions equidistant
from the same GT event — are extremely unlikely in practice.

**Filtering:**  
Predictions are filtered to only the `video_file` values present in the ground truth
file before matching. This prevents events from other videos from inflating or
deflating the FP count when a single `output/events.csv` covers multiple recordings.

---

## How to create ground truth (short guide for the brother)

**What you need:** VLC Media Player (free) and the original MP4 file.

**Steps:**

1. Open the video in VLC.
2. Enable the status bar: `View → Status Bar`. It shows the current position in
   `h:mm:ss` format. Convert to seconds yourself (e.g. 0:05:12 = 312 s), or use
   `Tools → Media Information → Statistics → Decoded video blocks` — though the
   simplest way is to right-click the progress bar and note the time.
3. Watch at 1× or 2× speed. When a bird clearly enters or exits the nest, pause
   and note:
   - The exact video filename (e.g. `nest_2026-06-01_10h.mp4`)
   - Whether it was an `entry` or `exit`
   - The timestamp in seconds (decimals are fine, e.g. `312.5`)
4. Create a CSV file in `data/ground_truth/` named after the video:
   `nest_2026-06-01_10h.csv` (match the video filename minus the extension, plus
   `.csv`).
5. Use `data/ground_truth/sample_ground_truth.csv` as a template — copy it,
   delete the placeholder rows, and fill in your own.

**Running the evaluation after labeling:**

```bash
python scripts/evaluate.py \
    --ground-truth data/ground_truth/nest_2026-06-01_10h.csv \
    --predictions output/events.csv \
    --tolerance 5.0
```

The script prints precision, recall, F1, and lists any missed events or false
positives. Exit code 0 means F1 ≥ 0.75 (good enough to proceed to Phase 2);
exit code 1 means the detector needs tuning.

**How much to label:**  
Labeling a single 1-hour block (expect ~20–60 entry/exit events for an active
nesting day) gives a reliable estimate. Labeling 2–3 hours across different times
of day (morning, afternoon, dusk) gives a more robust measurement.

---

## Blockers / assumptions

- **stdlib only** — `evaluate.py` intentionally uses only the Python standard
  library (`csv`, `argparse`, `pathlib`, `sys`). No pandas, numpy, or any
  third-party dependency is required to run it.
- **video_file column format** — The matching uses `video_file` values from the
  predictions CSV exactly as Phase 1 writes them (the value passed to the pipeline,
  e.g. `data/raw/nest_2026-06-01_10h.mp4` or just `nest_2026-06-01_10h.mp4`). The
  brother must use the same string in the ground truth CSV. If Phase 1 logs a full
  path but the brother writes only a filename, no events will match. The safest
  convention is to write only the basename in both files.
- **Comment lines in ground truth** — Lines starting with `#` are silently skipped,
  so the sample file's comment header is valid and won't cause parsing errors.
- **Tolerance drift** — The default 5-second tolerance accommodates minor timestamp
  drift between ATEAS export offsets and BirdLog's `frame_id / fps` calculation.
  If the brother observes systematic offsets larger than 5 s, `--tolerance` can be
  increased without code changes.
- **No pytest suite** — Phase 1-T is an evaluation *tool*, not a unit-test suite.
  The evaluation is driven by real footage + real ground truth, so the correctness
  check is the F1 gate (exit code), not a mock-based unit test.

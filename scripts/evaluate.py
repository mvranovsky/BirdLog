"""evaluate.py — Phase 1-T evaluation tool for BirdLog.

Compares Phase 1 predictions (output/events.csv) against hand-labeled ground
truth (data/ground_truth/*.csv) and reports precision, recall, and F1.

Usage:
    python scripts/evaluate.py \\
        --ground-truth data/ground_truth/nest_2026-06-01_10h.csv \\
        --predictions output/events.csv \\
        --tolerance 5.0

Exit codes:
    0 — F1 >= 0.75
    1 — F1 < 0.75  (or any input/parsing error)
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_ground_truth(path: Path) -> list[dict]:
    """Load ground truth CSV.  Required columns: video_file, event_type, timestamp_sec."""
    rows = []
    with open(path, newline="") as fh:
        # Skip comment lines (lines starting with '#')
        lines = [line for line in fh if not line.lstrip().startswith("#")]
    reader = csv.DictReader(lines)
    required = {"video_file", "event_type", "timestamp_sec"}
    if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
        missing = required - set(reader.fieldnames or [])
        print(f"ERROR: ground truth CSV is missing columns: {missing}", file=sys.stderr)
        sys.exit(1)
    for i, row in enumerate(reader, start=2):
        try:
            rows.append({
                "video_file": row["video_file"].strip(),
                "event_type": row["event_type"].strip().lower(),
                "timestamp_sec": float(row["timestamp_sec"]),
                "_line": i,
            })
        except ValueError:
            print(
                f"WARNING: skipping ground truth row {i} — "
                f"timestamp_sec is not a number: {row['timestamp_sec']!r}",
                file=sys.stderr,
            )
    return rows


def _load_predictions(path: Path) -> list[dict]:
    """Load predictions CSV.  Required columns: video_file, event_type, timestamp_sec."""
    rows = []
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"video_file", "event_type", "timestamp_sec"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            missing = required - set(reader.fieldnames or [])
            print(f"ERROR: predictions CSV is missing columns: {missing}", file=sys.stderr)
            sys.exit(1)
        for i, row in enumerate(reader, start=2):
            try:
                rows.append({
                    "video_file": row["video_file"].strip(),
                    "event_type": row["event_type"].strip().lower(),
                    "timestamp_sec": float(row["timestamp_sec"]),
                    "_line": i,
                })
            except ValueError:
                print(
                    f"WARNING: skipping prediction row {i} — "
                    f"timestamp_sec is not a number: {row['timestamp_sec']!r}",
                    file=sys.stderr,
                )
    return rows


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

def _match(
    gt_events: list[dict],
    pred_events: list[dict],
    tolerance: float,
) -> tuple[list[tuple[dict, dict]], list[dict], list[dict]]:
    """Greedy nearest-first matching within ±tolerance seconds, same event_type.

    Returns:
        matched  — list of (gt_row, pred_row) pairs
        fn_list  — unmatched GT events (False Negatives / missed events)
        fp_list  — unmatched predictions (False Positives)
    """
    # Build candidate pairs: (distance, gt_index, pred_index)
    candidates: list[tuple[float, int, int]] = []
    for gi, gt in enumerate(gt_events):
        for pi, pred in enumerate(pred_events):
            if gt["event_type"] != pred["event_type"]:
                continue
            if gt["video_file"] != pred["video_file"]:
                continue
            dist = abs(gt["timestamp_sec"] - pred["timestamp_sec"])
            if dist <= tolerance:
                candidates.append((dist, gi, pi))

    # Sort by distance (nearest first) so the best matches are consumed first
    candidates.sort(key=lambda x: x[0])

    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    matched: list[tuple[dict, dict]] = []

    for dist, gi, pi in candidates:
        if gi in matched_gt or pi in matched_pred:
            continue
        matched_gt.add(gi)
        matched_pred.add(pi)
        matched.append((gt_events[gi], pred_events[pi]))

    fn_list = [gt for i, gt in enumerate(gt_events) if i not in matched_gt]
    fp_list = [pred for i, pred in enumerate(pred_events) if i not in matched_pred]

    return matched, fn_list, fp_list


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _f1(precision: float, recall: float) -> float:
    if precision + recall == 0.0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _print_report(
    matched: list[tuple[dict, dict]],
    fn_list: list[dict],
    fp_list: list[dict],
) -> float:
    tp = len(matched)
    fn = len(fn_list)
    fp = len(fp_list)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = _f1(precision, recall)

    total_pred = tp + fp
    total_gt = tp + fn

    print(f"Precision: {precision:.2f}   ({tp} of {total_pred} predicted events matched a GT event)")
    print(f"Recall:    {recall:.2f}   ({tp} of {total_gt} GT events were detected)")
    print(f"F1:        {f1:.2f}")

    if fn_list:
        print(f"\nMissed events ({fn}):")
        for ev in sorted(fn_list, key=lambda e: (e["video_file"], e["timestamp_sec"])):
            print(f"  {ev['event_type']:<6} @ {ev['timestamp_sec']}s  [{ev['video_file']}]")
    else:
        print("\nMissed events: none")

    if fp_list:
        print(f"\nFalse positives ({fp}):")
        for ev in sorted(fp_list, key=lambda e: (e["video_file"], e["timestamp_sec"])):
            print(f"  {ev['event_type']:<6} @ {ev['timestamp_sec']}s  [{ev['video_file']}]")
    else:
        print("\nFalse positives: none")

    return f1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Phase 1 entry/exit predictions against hand-labeled ground truth.\n"
            "Exits with code 0 if F1 >= 0.75, else code 1."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--ground-truth", "-g",
        required=True,
        metavar="PATH",
        help="Path to the ground truth CSV (data/ground_truth/*.csv).",
    )
    parser.add_argument(
        "--predictions", "-p",
        required=True,
        metavar="PATH",
        help="Path to the predictions CSV (output/events.csv).",
    )
    parser.add_argument(
        "--tolerance", "-t",
        type=float,
        default=5.0,
        metavar="SECONDS",
        help=(
            "Maximum time difference (seconds) between a GT event and a prediction "
            "for them to be considered a match.  Default: 5.0"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    gt_path = Path(args.ground_truth)
    pred_path = Path(args.predictions)

    if not gt_path.exists():
        print(f"ERROR: ground truth file not found: {gt_path}", file=sys.stderr)
        sys.exit(1)
    if not pred_path.exists():
        print(f"ERROR: predictions file not found: {pred_path}", file=sys.stderr)
        sys.exit(1)
    if args.tolerance < 0:
        print("ERROR: --tolerance must be >= 0", file=sys.stderr)
        sys.exit(1)

    gt_events = _load_ground_truth(gt_path)
    all_pred_events = _load_predictions(pred_path)

    if not gt_events:
        print("WARNING: ground truth file contains no valid events.", file=sys.stderr)

    # Filter predictions to only the video files present in the ground truth file
    gt_videos: set[str] = {ev["video_file"] for ev in gt_events}
    pred_events = [p for p in all_pred_events if p["video_file"] in gt_videos]

    filtered_out = len(all_pred_events) - len(pred_events)
    if filtered_out:
        print(
            f"Note: {filtered_out} prediction(s) from other video files were excluded "
            f"(not present in ground truth file).",
        )

    print(
        f"\nEvaluating {len(gt_events)} GT event(s) vs {len(pred_events)} prediction(s) "
        f"(tolerance = ±{args.tolerance}s)\n"
        + "-" * 60
    )

    matched, fn_list, fp_list = _match(gt_events, pred_events, args.tolerance)
    f1 = _print_report(matched, fn_list, fp_list)

    print()
    if f1 >= 0.75:
        print(f"PASS  F1 {f1:.2f} >= 0.75")
        sys.exit(0)
    else:
        print(f"FAIL  F1 {f1:.2f} < 0.75")
        sys.exit(1)


if __name__ == "__main__":
    main()

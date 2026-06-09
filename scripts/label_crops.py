"""
BirdLog Phase 2/3 — Interactive keypress labeling tool for bird crops.

Displays each crop in an OpenCV window.  A single keypress labels and copies
the image to the appropriate subdirectory, then moves on to the next crop.
Already-labeled images are skipped on startup (progress persisted in
labels.json inside --out-dir).

Usage:
    # Sex labeling (Phase 2)
    python scripts/label_crops.py --mode sex  --crops-dir data/crops --out-dir data/labeled/sex

    # Prey labeling (Phase 3)
    python scripts/label_crops.py --mode prey --crops-dir data/crops --out-dir data/labeled/prey

Key bindings
------------
  Both modes
    s        skip (do not label; not written to labels.json)
    q / ESC  quit and save progress

  sex mode
    m        male
    f        female

  prey mode
    r        rodent
    i        insect
    b        bird
    l        lizard
    n        none

The --mode interface is intentionally stable: Phase 3 reuses this script by
passing --mode prey without any changes to this file.  The only difference is
which keybindings are active and which subdirectories are created under
--out-dir.

labels.json schema
------------------
{
    "nest_cam1_entry_342.5s_f10_3.jpg": "male",
    "nest_cam1_entry_342.5s_f15_3.jpg": "female",
    ...
}
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2

# ---------------------------------------------------------------------------
# Mode definitions
# ---------------------------------------------------------------------------

_MODES: dict[str, dict[str, str]] = {
    "sex": {
        "m": "male",
        "f": "female",
    },
    "prey": {
        "r": "rodent",
        "i": "insect",
        "b": "bird",
        "l": "lizard",
        "n": "none",
    },
}

_DISPLAY_SIZE = 400   # max dimension for the OpenCV preview window


def _resize_for_display(img):
    """Scale image so the longest side is at most _DISPLAY_SIZE pixels."""
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return img
    scale = _DISPLAY_SIZE / max(h, w)
    if scale >= 1.0:
        return img
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _load_labels(labels_path: Path) -> dict[str, str]:
    if labels_path.exists():
        with open(labels_path) as f:
            return json.load(f)
    return {}


def _save_labels(labels_path: Path, labels: dict[str, str]) -> None:
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    with open(labels_path, "w") as f:
        json.dump(labels, f, indent=2)
    print(f"\n[label_crops] Labels saved to {labels_path}")


def label_crops(
    crops_dir: Path,
    out_dir: Path,
    mode: str,
    keybindings: dict[str, str],
) -> None:
    """Main labeling loop."""
    labels_path = out_dir / "labels.json"
    labels = _load_labels(labels_path)

    # Collect all JPEG crops, sorted for reproducible order
    all_crops = sorted(crops_dir.glob("*.jpg")) + sorted(crops_dir.glob("*.jpeg"))
    if not all_crops:
        print(f"[label_crops] No JPEG files found in {crops_dir}")
        return

    # Filter out already-labeled images
    pending = [p for p in all_crops if p.name not in labels]

    total = len(all_crops)
    already_done = total - len(pending)
    print(
        f"[label_crops] Mode: {mode} | "
        f"{already_done} already labeled, {len(pending)} remaining"
    )
    if not pending:
        print("[label_crops] Nothing to label.")
        return

    # Create output subdirectories upfront
    for label in keybindings.values():
        (out_dir / label).mkdir(parents=True, exist_ok=True)

    # Build a human-readable key legend for the overlay
    hint_parts = [f"[{k}]={v}" for k, v in keybindings.items()]
    hint_parts += ["[s]=skip", "[q/ESC]=quit"]
    hint_text = "  ".join(hint_parts)

    window_name = f"BirdLog label ({mode})"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    labeled_this_session = 0

    try:
        for idx, crop_path in enumerate(pending):
            img = cv2.imread(str(crop_path))
            if img is None:
                print(f"[label_crops] WARNING: could not read {crop_path.name}, skipping.")
                continue

            display = _resize_for_display(img)
            # Draw hint text on the frame
            cv2.putText(
                display,
                hint_text,
                (4, display.shape[0] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )

            remaining = len(pending) - idx
            status = (
                f"[label_crops] {labeled_this_session} labeled this session, "
                f"{remaining} remaining — press Q to quit"
            )
            print(status, end="\r", flush=True)

            cv2.imshow(window_name, display)

            while True:
                key = cv2.waitKey(0)
                if key == -1:
                    # Window was closed by the user
                    print("\n[label_crops] Window closed — saving progress.")
                    _save_labels(labels_path, labels)
                    return

                ch = chr(key & 0xFF).lower()

                if ch in ("q",) or key == 27:  # q or ESC
                    print("\n[label_crops] Quit — saving progress.")
                    _save_labels(labels_path, labels)
                    return

                if ch == "s":
                    # Skip — do not persist, just move on
                    break

                if ch in keybindings:
                    label = keybindings[ch]
                    dest_dir = out_dir / label
                    dest_path = dest_dir / crop_path.name
                    shutil.copy2(str(crop_path), str(dest_path))
                    labels[crop_path.name] = label
                    labeled_this_session += 1
                    break
                # Any other key — ignore, keep waiting

    finally:
        cv2.destroyAllWindows()
        _save_labels(labels_path, labels)

    print(
        f"\n[label_crops] Session complete. "
        f"{labeled_this_session} new label(s) added "
        f"({len(labels)} total in labels.json)."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Interactive keypress labeling tool for BirdLog crops. "
            "Use --mode sex (Phase 2) or --mode prey (Phase 3)."
        )
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=list(_MODES.keys()),
        help="Labeling mode: 'sex' (Phase 2) or 'prey' (Phase 3)",
    )
    parser.add_argument(
        "--crops-dir",
        default="data/crops",
        help="Directory containing JPEG crops to label (default: data/crops)",
    )
    parser.add_argument(
        "--out-dir",
        help=(
            "Root output directory. Defaults to data/labeled/<mode>. "
            "Subdirectories (e.g. male/, female/) are created automatically."
        ),
    )
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent

    crops_dir = Path(args.crops_dir)
    if not crops_dir.is_absolute():
        crops_dir = project_root / crops_dir

    if not crops_dir.exists():
        print(f"Error: crops directory not found: {crops_dir}", file=sys.stderr)
        sys.exit(1)

    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        out_dir = project_root / "data" / "labeled" / args.mode
    if not out_dir.is_absolute():
        out_dir = project_root / out_dir

    keybindings = _MODES[args.mode]

    print(f"[label_crops] crops dir : {crops_dir}")
    print(f"[label_crops] output dir: {out_dir}")
    print(f"[label_crops] mode      : {args.mode}")
    print(f"[label_crops] keys      : { {k: v for k, v in keybindings.items()} }")

    label_crops(
        crops_dir=crops_dir,
        out_dir=out_dir,
        mode=args.mode,
        keybindings=keybindings,
    )


if __name__ == "__main__":
    main()

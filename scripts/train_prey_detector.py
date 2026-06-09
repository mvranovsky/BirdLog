"""
BirdLog Phase 3 — Fine-tune YOLOv8n for prey type detection on labeled crops.

Reads labeled crops from data/labeled/prey/{rodent,insect,bird,lizard,none}/,
builds a YOLO-format dataset in data/prey_dataset/, trains YOLOv8n, and copies
the best weights to --output.

Because the input images are already tightly cropped around the prey item, each
label file contains a single bounding box that covers the full image:
    {class_id} 0.5 0.5 1.0 1.0

Class IDs:
    rodent=0  insect=1  bird=2  lizard=3  none=4

Usage:
    python scripts/train_prey_detector.py
    python scripts/train_prey_detector.py --data-dir data/labeled/prey
    python scripts/train_prey_detector.py --output models/prey_detector.pt \\
        --epochs 50 --batch-size 16 --img-size 320
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CLASSES: list[str] = ["rodent", "insect", "bird", "lizard", "none"]
CLASS_ID: dict[str, int] = {name: idx for idx, name in enumerate(CLASSES)}

# Minimum total labeled images required before we attempt training.
MIN_IMAGES = 50

_IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLOv8n on labeled prey crops for 5-class prey detection."
    )
    parser.add_argument(
        "--data-dir",
        default="data/labeled/prey",
        help=(
            "Root directory containing one subdirectory per prey class "
            "(rodent/, insect/, bird/, lizard/, none/). "
            "Default: data/labeled/prey"
        ),
    )
    parser.add_argument(
        "--output",
        default="models/prey_detector.pt",
        help="Destination path for best weights after training. Default: models/prey_detector.pt",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs (default: 50)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size passed to YOLO trainer (default: 16)",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=320,
        help="Input image size for training (default: 320)",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------


def _collect_images(data_dir: Path) -> dict[str, list[Path]]:
    """Return a dict mapping class name → list of image paths.

    Only the five canonical classes are scanned.  Missing subdirectories are
    treated as empty (no error) because the user may not have labeled all
    classes yet.
    """
    result: dict[str, list[Path]] = {}
    for cls_name in CLASSES:
        cls_dir = data_dir / cls_name
        images: list[Path] = []
        if cls_dir.is_dir():
            for p in sorted(cls_dir.iterdir()):
                if p.suffix in _IMG_EXTENSIONS:
                    images.append(p)
        result[cls_name] = images
    return result


def _split(images: list[Path], val_ratio: float = 0.2) -> tuple[list[Path], list[Path]]:
    """Stratified 80/20 split within a single class.

    For very small classes (< 5 images) we still put at least one image in val
    and one in train.
    """
    if len(images) == 0:
        return [], []
    shuffled = list(images)
    random.shuffle(shuffled)
    n_val = max(1, round(len(shuffled) * val_ratio))
    n_val = min(n_val, len(shuffled) - 1)  # always keep at least one in train
    return shuffled[n_val:], shuffled[:n_val]  # train, val


def _write_label(label_path: Path, class_id: int) -> None:
    """Write a full-image YOLO bounding-box annotation: <id> 0.5 0.5 1.0 1.0"""
    label_path.write_text(f"{class_id} 0.5 0.5 1.0 1.0\n")


def build_yolo_dataset(
    class_images: dict[str, list[Path]],
    dataset_dir: Path,
) -> Path:
    """Build the YOLO directory tree and return the path to dataset.yaml.

    Structure created under dataset_dir::

        images/train/   (symlinked or copied images)
        images/val/
        labels/train/   (YOLO .txt annotation files)
        labels/val/
        dataset.yaml
    """
    for split in ("train", "val"):
        (dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    total_train = 0
    total_val = 0

    for cls_name, images in class_images.items():
        if not images:
            continue
        cls_id = CLASS_ID[cls_name]
        train_imgs, val_imgs = _split(images)

        for split_name, split_imgs in (("train", train_imgs), ("val", val_imgs)):
            img_dst_dir = dataset_dir / "images" / split_name
            lbl_dst_dir = dataset_dir / "labels" / split_name

            for src in split_imgs:
                # Use a unique filename: <class>_<original_stem><suffix>
                dst_name = f"{cls_name}_{src.name}"
                dst_img = img_dst_dir / dst_name
                shutil.copy2(src, dst_img)

                # Write the full-image bounding-box label
                lbl_file = lbl_dst_dir / (dst_img.stem + ".txt")
                _write_label(lbl_file, cls_id)

        total_train += len(train_imgs)
        total_val += len(val_imgs)

    print(f"[train_prey] Dataset split: {total_train} train, {total_val} val")

    # Write dataset.yaml (YOLO expects absolute path for 'path')
    yaml_path = dataset_dir / "dataset.yaml"
    yaml_lines = [
        f"path: {dataset_dir.resolve()}",
        "train: images/train",
        "val: images/val",
        "nc: 5",
        f"names: {CLASSES}",
        "",
    ]
    yaml_path.write_text("\n".join(yaml_lines))
    print(f"[train_prey] Dataset YAML written → {yaml_path}")
    return yaml_path


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train(args: argparse.Namespace) -> None:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        print(
            f"Error: missing dependency — {exc}\n"
            "Install with: pip install ultralytics",
            file=sys.stderr,
        )
        sys.exit(1)

    random.seed(42)

    project_root = Path(__file__).parent.parent

    # Resolve paths relative to project root when not absolute.
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = project_root / data_dir

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = project_root / output_path

    dataset_dir = project_root / "data" / "prey_dataset"

    # ------------------------------------------------------------------
    # Step 1 — Check data availability
    # ------------------------------------------------------------------
    class_images = _collect_images(data_dir)
    total_images = sum(len(v) for v in class_images.values())

    print("[train_prey] Labeled image counts per class:")
    for cls_name in CLASSES:
        count = len(class_images[cls_name])
        bar = "#" * count
        print(f"  {cls_name:8}: {count:4}  {bar}")
    print(f"  {'TOTAL':8}: {total_images:4}")

    if total_images < MIN_IMAGES:
        print(
            f"\n[train_prey] Not enough labeled data to train "
            f"({total_images} images, need at least {MIN_IMAGES}).\n"
            "Label more crops with:\n"
            "  python scripts/label_crops.py --mode prey"
        )
        sys.exit(0)

    # ------------------------------------------------------------------
    # Step 2 — Build YOLO dataset layout
    # ------------------------------------------------------------------
    # Remove any previous dataset build to avoid stale splits.
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    dataset_dir.mkdir(parents=True)

    yaml_path = build_yolo_dataset(class_images, dataset_dir)

    # ------------------------------------------------------------------
    # Step 3 — Train
    # ------------------------------------------------------------------
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"\n[train_prey] Starting training:\n"
        f"  model    : yolov8n.pt\n"
        f"  epochs   : {args.epochs}\n"
        f"  batch    : {args.batch_size}\n"
        f"  img-size : {args.img_size}\n"
        f"  project  : {project_root / 'models'}\n"
        f"  name     : prey_detector\n"
    )

    model = YOLO("yolov8n.pt")
    results = model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        batch=args.batch_size,
        imgsz=args.img_size,
        project=str(project_root / "models"),
        name="prey_detector",
        exist_ok=True,
    )

    # ------------------------------------------------------------------
    # Step 4 — Copy best weights to --output
    # ------------------------------------------------------------------
    # Ultralytics saves best.pt to <project>/<name>/weights/best.pt
    best_pt = project_root / "models" / "prey_detector" / "weights" / "best.pt"
    if best_pt.exists():
        shutil.copy2(best_pt, output_path)
        print(f"\n[train_prey] Best weights copied → {output_path}")
    else:
        print(
            f"\n[train_prey] Warning: expected best weights at {best_pt} — not found. "
            "Check the ultralytics training output directory.",
            file=sys.stderr,
        )

    # ------------------------------------------------------------------
    # Step 5 — Print validation mAP
    # ------------------------------------------------------------------
    try:
        # results.results_dict is populated after .train() in ultralytics >= 8.2
        metrics = results.results_dict
        map50 = metrics.get("metrics/mAP50(B)", None)
        map50_95 = metrics.get("metrics/mAP50-95(B)", None)

        print("\n--- Validation metrics (best checkpoint) ---")
        if map50 is not None:
            print(f"  mAP@50      : {map50:.4f}")
        if map50_95 is not None:
            print(f"  mAP@50-95   : {map50_95:.4f}")
        if map50 is None and map50_95 is None:
            print("  (metrics not available — check ultralytics logs above)")
        print("--------------------------------------------")
    except Exception as exc:  # noqa: BLE001
        print(f"[train_prey] Could not extract mAP from results: {exc}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()

"""
BirdLog Phase 2 — Fine-tune MobileNetV3-Small for male/female sex classification.

Loads labeled crops from data/labeled/sex/male/ and data/labeled/sex/female/,
applies an 80/20 stratified train/val split, trains for the specified number of
epochs, and saves the best-val-accuracy checkpoint.  At the end it prints a
confusion matrix and per-class F1 on the validation set.

Usage:
    python scripts/train_sex_classifier.py
    python scripts/train_sex_classifier.py --data-dir data/labeled/sex --epochs 20
    python scripts/train_sex_classifier.py --output models/sex_classifier.pt --batch-size 16
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune MobileNetV3-Small for kestrel sex (male/female) classification."
    )
    parser.add_argument(
        "--data-dir",
        default="data/labeled/sex",
        help="Root dir with male/ and female/ subdirectories (default: data/labeled/sex)",
    )
    parser.add_argument(
        "--output",
        default="models/sex_classifier.pt",
        help="Path for the best checkpoint (default: models/sex_classifier.pt)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Number of training epochs (default: 20)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size (default: 16)",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------

_CLASSES = ["female", "male"]   # alphabetical → consistent with ImageFolder
_IMG_SIZE = 224


def _collect_samples(data_dir: Path) -> tuple[list[tuple[Path, int]], list[int]]:
    """Return (samples, labels) where samples are (path, class_idx) tuples."""
    samples: list[tuple[Path, int]] = []
    labels: list[int] = []
    for cls_idx, cls_name in enumerate(_CLASSES):
        cls_dir = data_dir / cls_name
        if not cls_dir.exists():
            continue
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
            for p in sorted(cls_dir.glob(ext)):
                samples.append((p, cls_idx))
                labels.append(cls_idx)
    return samples, labels


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train(args: argparse.Namespace) -> None:
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, Dataset, SubsetRandomSampler
        from torchvision import transforms
        from torchvision.models import mobilenet_v3_small
        from PIL import Image
    except ImportError as exc:
        print(
            f"Error: missing dependency — {exc}\n"
            "Install with: pip install torch torchvision pillow",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import confusion_matrix, f1_score
    except ImportError as exc:
        print(
            f"Error: missing dependency — {exc}\n"
            "Install with: pip install scikit-learn",
            file=sys.stderr,
        )
        sys.exit(1)

    project_root = Path(__file__).parent.parent

    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = project_root / data_dir

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = project_root / output_path

    # ------------------------------------------------------------------
    # Validate data directories
    # ------------------------------------------------------------------
    male_dir = data_dir / "male"
    female_dir = data_dir / "female"

    male_count = len(list(male_dir.glob("*.jpg")) + list(male_dir.glob("*.jpeg")) + list(male_dir.glob("*.png"))) if male_dir.exists() else 0
    female_count = len(list(female_dir.glob("*.jpg")) + list(female_dir.glob("*.jpeg")) + list(female_dir.glob("*.png"))) if female_dir.exists() else 0

    if male_count == 0 or female_count == 0:
        print(
            f"[train_sex] Not enough labeled data to train.\n"
            f"  male/   : {male_count} image(s) in {male_dir}\n"
            f"  female/ : {female_count} image(s) in {female_dir}\n"
            "Label more crops with:  python scripts/label_crops.py --mode sex"
        )
        sys.exit(0)

    samples, labels = _collect_samples(data_dir)
    print(
        f"[train_sex] Dataset: {len(samples)} images "
        f"({male_count} male, {female_count} female)"
    )

    if len(samples) < 4:
        print("[train_sex] Need at least 4 samples (2 per class) for an 80/20 split.", file=sys.stderr)
        sys.exit(1)

    # ------------------------------------------------------------------
    # Stratified 80/20 split
    # ------------------------------------------------------------------
    indices = list(range(len(samples)))
    train_idx, val_idx = train_test_split(
        indices, test_size=0.2, stratify=labels, random_state=42
    )
    print(f"[train_sex] Split: {len(train_idx)} train, {len(val_idx)} val")

    # ------------------------------------------------------------------
    # Transforms
    # ------------------------------------------------------------------
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(_IMG_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(_IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # ------------------------------------------------------------------
    # Dataset class
    # ------------------------------------------------------------------
    class CropDataset(Dataset):
        def __init__(self, samples: list[tuple[Path, int]], transform=None):
            self._samples = samples
            self._transform = transform

        def __len__(self) -> int:
            return len(self._samples)

        def __getitem__(self, idx: int):
            path, label = self._samples[idx]
            img = Image.open(path).convert("RGB")
            if self._transform:
                img = self._transform(img)
            return img, label

    full_dataset_train = CropDataset(samples, train_transform)
    full_dataset_val = CropDataset(samples, val_transform)

    train_loader = DataLoader(
        full_dataset_train,
        batch_size=args.batch_size,
        sampler=SubsetRandomSampler(train_idx),
        num_workers=0,
        pin_memory=True,
    )
    val_loader = DataLoader(
        full_dataset_val,
        batch_size=args.batch_size,
        sampler=SubsetRandomSampler(val_idx),
        num_workers=0,
        pin_memory=True,
    )

    # ------------------------------------------------------------------
    # Model — MobileNetV3-Small, freeze all but last 4 conv blocks + head
    # ------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train_sex] Device: {device}")

    model = mobilenet_v3_small(weights="IMAGENET1K_V1")

    # Freeze ALL parameters first, then selectively unfreeze.
    for param in model.parameters():
        param.requires_grad = False

    # model.features is a Sequential of 13 blocks (indices 0–12).
    # Unfreeze last 4 conv blocks: indices 9, 10, 11, 12.
    for block in list(model.features.children())[-4:]:
        for param in block.parameters():
            param.requires_grad = True

    # Replace classifier head for binary classification.
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, 2)
    # Unfreeze entire classifier head.
    for param in model.classifier.parameters():
        param.requires_grad = True

    model = model.to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[train_sex] Trainable params: {trainable:,} / {total:,}")

    # ------------------------------------------------------------------
    # Optimizer & loss
    # ------------------------------------------------------------------
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-4,
        weight_decay=1e-4,
    )
    criterion = nn.CrossEntropyLoss()

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_acc = 0.0

    print(f"\n{'Epoch':>5}  {'Train Loss':>11}  {'Val Acc':>8}")
    print("-" * 30)

    for epoch in range(1, args.epochs + 1):
        # --- Train ---
        model.train()
        running_loss = 0.0
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, lbls)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)

        train_loss = running_loss / len(train_idx)

        # --- Validate ---
        model.eval()
        correct = 0
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                preds = model(imgs).argmax(dim=1)
                correct += (preds == lbls).sum().item()

        val_acc = correct / len(val_idx)
        print(f"{epoch:>5}  {train_loss:>11.4f}  {val_acc:>8.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), str(output_path))

    print(f"\n[train_sex] Best val accuracy: {best_val_acc:.4f}  checkpoint → {output_path}")

    # ------------------------------------------------------------------
    # Confusion matrix + per-class F1 on validation set
    # ------------------------------------------------------------------
    model.load_state_dict(torch.load(str(output_path), map_location=device))
    model.eval()

    all_preds: list[int] = []
    all_targets: list[int] = []
    with torch.no_grad():
        for imgs, lbls in val_loader:
            imgs = imgs.to(device)
            preds = model(imgs).argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_targets.extend(lbls.tolist())

    cm = confusion_matrix(all_targets, all_preds, labels=[0, 1])
    f1_per_class = f1_score(all_targets, all_preds, average=None, labels=[0, 1], zero_division=0)
    f1_macro = f1_score(all_targets, all_preds, average="macro", zero_division=0)

    print("\n--- Validation results (best checkpoint) ---")
    print(f"{'':12} {'pred female':>12} {'pred male':>12}")
    print(f"{'true female':12} {cm[0][0]:>12} {cm[0][1]:>12}")
    print(f"{'true male':12} {cm[1][0]:>12} {cm[1][1]:>12}")
    print()
    for cls_idx, cls_name in enumerate(_CLASSES):
        print(f"  F1 ({cls_name:6}): {f1_per_class[cls_idx]:.4f}")
    print(f"  F1 (macro) : {f1_macro:.4f}")
    print("--------------------------------------------")


def main() -> None:
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()

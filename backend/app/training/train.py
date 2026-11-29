"""
Fine-tune the ResNet18 classifier on the prepared chest X-ray dataset.

Usage:
    python -m app.training.train --epochs 12

Produces: backend/artifacts/checkpoint.pt (+ training_history.json)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

BACKEND_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND_DIR))

from app.models.classifier import build_model, get_best_device, CLASS_NAMES, IMG_SIZE  # noqa: E402


def get_transforms(train: bool):
    if train:
        return transforms.Compose([
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if train:
                optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            if train:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=BACKEND_DIR / "data" / "dataset")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out", type=Path, default=BACKEND_DIR / "artifacts" / "checkpoint.pt")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite an existing checkpoint at --out (e.g. the Colab-trained one).")
    args = parser.parse_args()

    if args.out.exists() and not args.force:
        raise SystemExit(
            f"{args.out} already exists and would be overwritten. The shipped checkpoint was trained "
            f"on Colab on ~3,350 images; retraining on the small bundled set gives a much weaker model. "
            f"Pass --out somewhere else, or --force to replace it."
        )

    device = get_best_device()
    print(f"Using device: {device}"
          + (" (Apple Silicon GPU)" if device == "mps" else ""))

    train_ds = datasets.ImageFolder(args.data_dir / "train", transform=get_transforms(train=True))
    val_ds = datasets.ImageFolder(args.data_dir / "val", transform=get_transforms(train=False))
    assert train_ds.classes == CLASS_NAMES, f"Expected {CLASS_NAMES}, got {train_ds.classes}"

    # Class weights to counter the normal/pneumonia imbalance in this tiny demo dataset.
    counts = [0] * len(CLASS_NAMES)
    for _, label in train_ds.samples:
        counts[label] += 1
    weights = torch.tensor([sum(counts) / (len(counts) * c) for c in counts], dtype=torch.float32)
    print("Class counts:", dict(zip(CLASS_NAMES, counts)), "-> loss weights:", weights.tolist())

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = build_model(pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_acc = 0.0
    history = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        dt = time.time() - t0
        print(f"Epoch {epoch:2d}/{args.epochs} | train_loss={train_loss:.3f} train_acc={train_acc:.3f} "
              f"| val_loss={val_loss:.3f} val_acc={val_acc:.3f} | {dt:.1f}s")
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                         "val_loss": val_loss, "val_acc": val_acc})

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": CLASS_NAMES,
                "val_acc": val_acc,
            }, args.out)

    (args.out.parent / "training_history.json").write_text(json.dumps(history, indent=2))
    print(f"\nBest val_acc={best_val_acc:.3f}. Checkpoint saved to {args.out}")


if __name__ == "__main__":
    main()

"""
Prepare the chest X-ray dataset into a torchvision ImageFolder layout:

    data/dataset/train/{normal,pneumonia}/*   used to fit the model
    data/dataset/val/{normal,pneumonia}/*     used by train.py to pick the best epoch
    data/dataset/test/{normal,pneumonia}/*    never seen during training; used by
                                              evaluate.py and as the app's demo images

Source: a small, real, cited subset of the IEEE8023 COVID Chest X-ray
Dataset (https://github.com/ieee8023/covid-chestxray-dataset), which
aggregates chest radiographs from published clinical case reports.
Each image's originating case (DOI / URL) is preserved in
data/case_selection.json so citations can be shown alongside model
predictions later in the RAG + LLM explanation layer.

Images are split by clinical case, not by image: several cases contribute
more than one X-ray of the same patient, and letting those straddle
train and test would make the test score look better than it is.

NOTE ON SCALE: this repo ships with ~73 hand-picked images so the whole
pipeline (train -> Grad-CAM -> RAG -> LLM explanation -> API -> UI) can be
exercised quickly and offline. It is NOT enough data for a clinically
reliable classifier -- the test split is only a handful of images per
class. For a real result use app/training/import_external_dataset.py with
the Kaggle "Chest X-Ray Images (Pneumonia)" dataset (~5,800 images).
"""
import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

RANDOM_SEED = 42
SPLITS = ("train", "val", "test")
CLASSES = ("normal", "pneumonia")


def split_by_group(items, group_key, val_fraction, test_fraction, rng):
    """
    Split `items` into {"train", "val", "test"} lists, keeping every item that
    shares a group_key(item) (e.g. the same patient) in the same split.
    Groups are dealt out in shuffled order: test until it holds test_fraction
    of the items, then val until val_fraction, then everything else to train.
    """
    groups = defaultdict(list)
    for item in items:
        groups[group_key(item)].append(item)
    keys = sorted(groups)
    rng.shuffle(keys)

    out = {s: [] for s in SPLITS}
    for key in keys:
        if len(out["test"]) < test_fraction * len(items):
            out["test"].extend(groups[key])
        elif len(out["val"]) < val_fraction * len(items):
            out["val"].extend(groups[key])
        else:
            out["train"].extend(groups[key])
    if not out["train"]:
        raise ValueError("Not enough groups left for a training split; lower val/test fractions.")
    return out


def replace_dir(new_dir: Path, out_dir: Path):
    """Swap a fully written new_dir into place, so a crash never leaves out_dir half-built."""
    old_dir = out_dir.with_name(out_dir.name + "_old")
    if old_dir.exists():
        shutil.rmtree(old_dir)
    if out_dir.exists():
        out_dir.rename(old_dir)
    new_dir.rename(out_dir)
    if old_dir.exists():
        shutil.rmtree(old_dir)


def build(raw_dir: Path, selection_path: Path, out_dir: Path,
          val_fraction: float = 0.15, test_fraction: float = 0.2):
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    rng = random.Random(RANDOM_SEED)

    new_dir = out_dir.with_name(out_dir.name + "_new")
    if new_dir.exists():
        shutil.rmtree(new_dir)
    for split in SPLITS:
        for cls in CLASSES:
            (new_dir / split / cls).mkdir(parents=True)

    stats = {s: {c: 0 for c in CLASSES} for s in SPLITS}
    missing = []
    for cls in CLASSES:
        # Same case URL/DOI = same patient's case report.
        splits = split_by_group(selection[cls], lambda it: it["url"] or it["doi"] or it["filename"],
                                val_fraction, test_fraction, rng)
        for split, split_items in splits.items():
            for item in split_items:
                src = raw_dir / item["filename"]
                if not src.exists():
                    missing.append(item["filename"])
                    continue
                shutil.copyfile(src, new_dir / split / cls / item["filename"])
                stats[split][cls] += 1

    replace_dir(new_dir, out_dir)
    print("Dataset prepared at", out_dir)
    print(json.dumps(stats, indent=2))
    if missing:
        print(f"WARNING: {len(missing)} files listed in selection were not found and were skipped:")
        for m in missing:
            print("  -", m)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    here = Path(__file__).resolve().parents[2]  # backend/
    parser.add_argument("--raw_dir", type=Path, default=here / "data" / "raw_images")
    parser.add_argument("--selection", type=Path, default=here / "data" / "case_selection.json")
    parser.add_argument("--out_dir", type=Path, default=here / "data" / "dataset")
    parser.add_argument("--val_fraction", type=float, default=0.15)
    parser.add_argument("--test_fraction", type=float, default=0.2)
    args = parser.parse_args()
    build(args.raw_dir, args.selection, args.out_dir, args.val_fraction, args.test_fraction)

"""
Import a larger external chest X-ray dataset (e.g. the classic Kaggle
"Chest X-Ray Images (Pneumonia)" dataset, or the Google-Drive-hosted copy
of it) into this project's train/val layout, replacing the small ~73-image
bundled demo dataset.

This is deliberately layout-agnostic: real-world copies of this dataset
show up with different folder shapes --

    chest_xray/train/NORMAL/*.jpeg
    chest_xray/train/PNEUMONIA/*.jpeg
    chest_xray/test/NORMAL/*.jpeg
    chest_xray/test/PNEUMONIA/*.jpeg
    chest_xray/val/NORMAL/*.jpeg          (only ~16 images in the original)
    chest_xray/val/PNEUMONIA/*.jpeg

...or flattened, lowercase, with bacterial/viral pneumonia in
sub-subfolders, zipped with an extra nesting level, etc. Rather than
hard-coding one shape, this script walks the WHOLE extracted tree,
classifies every directory by name (case-insensitive "normal" / "pneumonia"
substring match), collects every image file under matching directories
(at any depth), pools them all, and does its own patient-grouped
train/val/test split -- because the original Kaggle "val" split (16 images) is too small
to be a meaningful validation set on its own.

Usage:
    python -m app.training.import_external_dataset --source /path/to/extracted/Chest_XRay_Datasets

If your download is a .zip, extract it first:
    unzip Chest_XRay_Datasets.zip -d Chest_XRay_Datasets

After this finishes, backend/data/dataset/{train,val,test}/{normal,pneumonia}/
is fully replaced by the imported data. Just re-run
`python -m app.training.train` afterwards -- nothing else changes.
"""
import argparse
import random
import re
import shutil
from pathlib import Path

from app.training.prepare_dataset import SPLITS, replace_dir, split_by_group

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
NORMAL_RE = re.compile(r"normal", re.IGNORECASE)
PNEUMONIA_RE = re.compile(r"pneumonia", re.IGNORECASE)
# Directory names that indicate an existing split -- we ignore these as a
# split boundary (see module docstring) but still want to recognize them
# so a directory literally named "train"/"test"/"val" doesn't get treated
# as a class name by mistake.
SPLIT_NAME_RE = re.compile(r"^(train|test|val|valid|validation)$", re.IGNORECASE)


# Kaggle filenames carry a patient id: "person1_bacteria_1.jpeg",
# "IM-0115-0001.jpeg", "NORMAL2-IM-0019-0001.jpeg". One patient can have
# several X-rays, which must all land in the same split.
PATIENT_RE = re.compile(r"(person\d+|IM-\d+)", re.IGNORECASE)


def patient_key(path: Path) -> str:
    m = PATIENT_RE.search(path.name)
    return m.group(1).lower() if m else path.stem


def classify_dir(dirname: str):
    if PNEUMONIA_RE.search(dirname):
        return "pneumonia"
    if NORMAL_RE.search(dirname):
        return "normal"
    return None


def collect_images_by_class(source: Path):
    """
    Walk the whole tree. A directory belongs to a class if its name matches
    NORMAL_RE/PNEUMONIA_RE (checked innermost-first so e.g. a "bacteria"
    folder nested under "PNEUMONIA" still counts as pneumonia). Every image
    file anywhere under a matching directory is collected for that class.
    """
    found = {"normal": [], "pneumonia": []}
    for path in source.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        cls = None
        for parent in path.parents:
            if parent == source:
                break
            if SPLIT_NAME_RE.match(parent.name):
                continue
            cls = classify_dir(parent.name)
            if cls:
                break
        if cls:
            found[cls].append(path)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).resolve().parents[2]  # backend/
    parser.add_argument("--source", type=Path, required=True,
                         help="Path to the EXTRACTED dataset folder (not the .zip)")
    parser.add_argument("--out_dir", type=Path, default=here / "data" / "dataset")
    parser.add_argument("--val_fraction", type=float, default=0.15)
    parser.add_argument("--test_fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_per_class", type=int, default=0,
                         help="Optional cap per class (0 = no cap) -- useful to keep CPU training time "
                              "reasonable; the full Kaggle set is ~5,800 images.")
    args = parser.parse_args()

    if not args.source.exists():
        raise SystemExit(f"--source path does not exist: {args.source}")

    found = collect_images_by_class(args.source)
    print(f"Found {len(found['normal'])} normal images, {len(found['pneumonia'])} pneumonia images "
          f"under {args.source}")
    if not found["normal"] or not found["pneumonia"]:
        raise SystemExit(
            "Could not find both classes under --source. This script matches directories whose "
            "name CONTAINS 'normal' or 'pneumonia' (case-insensitive), at any depth. If your "
            "dataset uses different class names, rename the folders (or edit NORMAL_RE / "
            "PNEUMONIA_RE at the top of this script) and re-run."
        )

    rng = random.Random(args.seed)

    # Build the new dataset next to the old one and swap it in only once every
    # file is copied: a bad --source or a crash halfway never loses the old data.
    out_dir = args.out_dir.resolve()
    if out_dir == args.source.resolve() or out_dir in args.source.resolve().parents:
        raise SystemExit("--source must not be inside --out_dir (it would be replaced).")
    new_dir = out_dir.with_name(out_dir.name + "_new")
    if new_dir.exists():
        shutil.rmtree(new_dir)
    for split in SPLITS:
        for cls in ("normal", "pneumonia"):
            (new_dir / split / cls).mkdir(parents=True)

    stats = {split: {} for split in SPLITS}
    for cls, paths in found.items():
        paths = sorted(paths)
        rng.shuffle(paths)
        if args.max_per_class:
            paths = paths[:args.max_per_class]
        splits = split_by_group(paths, patient_key, args.val_fraction, args.test_fraction, rng)

        for split, split_paths in splits.items():
            for i, src in enumerate(split_paths):
                # Namespace filenames by their original relative path to
                # avoid collisions between e.g. train/ and test/ folders
                # that both contain "person1_bacteria_1.jpeg".
                safe_name = "_".join(src.relative_to(args.source).parts)
                dst = new_dir / split / cls / safe_name
                if dst.exists():
                    dst = new_dir / split / cls / f"{i}_{safe_name}"
                shutil.copyfile(src, dst)
            stats[split][cls] = len(split_paths)

    replace_dir(new_dir, out_dir)
    print("Imported dataset ->", args.out_dir)
    for split in SPLITS:
        print(f"{split}:", stats[split])
    print("\nNote: backend/data/case_selection.json (per-image real-case citations) still reflects "
          "the original small bundled dataset, not this import -- the RAG evidence corpus "
          "(general_evidence.json) is unaffected either way. Re-run training now:\n"
          "    python -m app.training.train --epochs 15\n"
          "(fewer epochs than the small-dataset default are usually needed with this much more data.)")


if __name__ == "__main__":
    main()

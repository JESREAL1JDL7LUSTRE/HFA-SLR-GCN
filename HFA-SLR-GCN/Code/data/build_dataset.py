"""
Creates train/val/test split CSVs from the raw FSL-105 video folder.
Split ratio: 70% train, 15% val, 15% test (stratified by class).

If DATASET/FSL-105 is in metadata+clips format (labels.csv + clips/<id>),
it normalizes videos into class folders first.
"""

import argparse
import csv
import os
import random
import re
import shutil
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from sklearn.model_selection import train_test_split

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".MP4", ".AVI", ".MOV", ".MKV"}


def slugify(name: str) -> str:
    value = name.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value or "unknown"


def list_class_dirs(dataset_root: Path) -> List[Path]:
    return [d for d in sorted(dataset_root.iterdir()) if d.is_dir() and d.name != "clips"]


def list_videos(folder: Path) -> List[Path]:
    return [p for p in sorted(folder.iterdir()) if p.is_file() and p.suffix in VIDEO_EXTS]


def has_class_folder_layout(dataset_root: Path) -> bool:
    class_dirs = list_class_dirs(dataset_root)
    if not class_dirs:
        return False
    non_empty = sum(1 for d in class_dirs if len(list_videos(d)) > 0)
    return non_empty > 0


def _safe_link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def normalize_from_clips_metadata(dataset_root: Path) -> int:
    labels_path = dataset_root / "labels.csv"
    clips_root = dataset_root / "clips"
    if not labels_path.exists() or not clips_root.exists():
        return 0

    # Some dumps place class-id folders at DATASET/FSL-105/clips/clips/<id>
    nested = clips_root / "clips"
    if nested.exists() and nested.is_dir():
        clips_root = nested

    id_to_slug: Dict[str, str] = {}
    with labels_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise RuntimeError(f"labels.csv has no header: {labels_path}")

        normalized_fields = {name.strip().lstrip("\ufeff").lower(): name for name in reader.fieldnames}
        id_key = normalized_fields.get("id")
        label_key = normalized_fields.get("label")
        if not id_key or not label_key:
            raise RuntimeError(
                f"labels.csv must contain 'id' and 'label' columns. Found: {reader.fieldnames}"
            )

        for row in reader:
            cls_id = str(row[id_key]).strip()
            label = str(row[label_key]).strip()
            id_to_slug[cls_id] = slugify(label)

    created = 0
    for class_id_dir in sorted(clips_root.iterdir()):
        if not class_id_dir.is_dir():
            continue
        class_id = class_id_dir.name
        if class_id not in id_to_slug:
            continue
        class_slug = id_to_slug[class_id]
        class_out_dir = dataset_root / class_slug
        class_out_dir.mkdir(parents=True, exist_ok=True)

        for src in sorted(class_id_dir.iterdir()):
            if not src.is_file() or src.suffix not in VIDEO_EXTS:
                continue
            dst = class_out_dir / f"{class_slug}_{class_id}_{src.name}"
            _safe_link_or_copy(src, dst)
            created += 1

    return created


def collect_samples(dataset_root: Path) -> Tuple[List[Tuple[str, int]], Dict[str, int]]:
    classes = sorted(d.name for d in list_class_dirs(dataset_root) if len(list_videos(d)) > 0)
    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}

    all_samples: List[Tuple[str, int]] = []
    for cls in classes:
        cls_dir = dataset_root / cls
        for v in list_videos(cls_dir):
            all_samples.append((str(v), class_to_idx[cls]))

    return all_samples, class_to_idx


def write_split(path: Path, rows: Sequence[Tuple[str, int]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["video_path", "label"])
        for video_path, label in rows:
            writer.writerow([video_path, label])


def build_splits(
    dataset_root: str = "DATASET/FSL-105",
    output_dir: str = "DATASET/FSL-105-splits",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> None:
    if train_ratio <= 0 or val_ratio <= 0 or train_ratio + val_ratio >= 1:
        raise ValueError("Ratios must satisfy train_ratio > 0, val_ratio > 0, and train_ratio + val_ratio < 1")

    random.seed(seed)
    dataset_root_path = Path(dataset_root)
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    if not has_class_folder_layout(dataset_root_path):
        created = normalize_from_clips_metadata(dataset_root_path)
        if created > 0:
            print(f"Normalized metadata+clips layout into class folders ({created} linked/copied files).")

    all_samples, class_to_idx = collect_samples(dataset_root_path)
    if not all_samples:
        raise RuntimeError(
            "No video samples found. Ensure DATASET/FSL-105 contains class folders with videos, "
            "or labels.csv + clips/<id>/ videos."
        )

    with (output_dir_path / "label_map.txt").open("w", encoding="utf-8") as f:
        for cls, idx in class_to_idx.items():
            f.write(f"{idx}\t{cls}\n")
    print(f"Saved label map: {len(class_to_idx)} classes")

    paths = [s[0] for s in all_samples]
    labels = [s[1] for s in all_samples]

    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        paths,
        labels,
        test_size=(1 - train_ratio),
        random_state=seed,
        stratify=labels,
    )

    val_ratio_adjusted = val_ratio / (1 - train_ratio)
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths,
        temp_labels,
        test_size=(1 - val_ratio_adjusted),
        random_state=seed,
        stratify=temp_labels,
    )

    write_split(output_dir_path / "train.csv", list(zip(train_paths, train_labels)))
    write_split(output_dir_path / "val.csv", list(zip(val_paths, val_labels)))
    write_split(output_dir_path / "test.csv", list(zip(test_paths, test_labels)))

    total = len(all_samples)
    print(f"Saved train.csv - {len(train_paths)} samples")
    print(f"Saved val.csv - {len(val_paths)} samples")
    print(f"Saved test.csv - {len(test_paths)} samples")
    print("\nSplit complete:")
    print(f"  Train: {len(train_paths)} ({len(train_paths) / total * 100:.1f}%)")
    print(f"  Val:   {len(val_paths)} ({len(val_paths) / total * 100:.1f}%)")
    print(f"  Test:  {len(test_paths)} ({len(test_paths) / total * 100:.1f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build stratified train/val/test splits for FSL-105")
    parser.add_argument("--dataset_root", default="DATASET/FSL-105")
    parser.add_argument("--output_dir", default="DATASET/FSL-105-splits")
    parser.add_argument("--train_ratio", type=float, default=0.70)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    build_splits(
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

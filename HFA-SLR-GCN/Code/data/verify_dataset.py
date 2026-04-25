import argparse
from pathlib import Path


def count_videos(path: Path) -> int:
    exts = ("*.mp4", "*.avi", "*.mov", "*.MOV", "*.MP4", "*.AVI")
    return sum(len(list(path.glob(ext))) for ext in exts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify FSL-105 class-folder video layout.")
    parser.add_argument("--dataset_root", default="DATASET/FSL-105", help="Path to FSL-105 root folder")
    parser.add_argument("--min_videos", type=int, default=10, help="Minimum videos required per class")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    classes = [d for d in sorted(dataset_root.iterdir()) if d.is_dir() and d.name != "clips"]
    print(f"Total classes found: {len(classes)}")

    if len(classes) == 0:
        print("\n[WARN] No class folders found. Dataset may still be in clips+metadata format.")
        return

    issues = []
    for cls in classes:
        n_videos = count_videos(cls)
        if n_videos < args.min_videos:
            issues.append(f"  [WARN] {cls.name}: only {n_videos} videos")
        else:
            print(f"  [OK] {cls.name}: {n_videos} videos")

    if issues:
        print("\nClasses with low video counts:")
        for line in issues:
            print(line)
    else:
        print("\n[OK] All classes have sufficient videos.")


if __name__ == "__main__":
    main()

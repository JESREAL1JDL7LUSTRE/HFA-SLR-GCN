# 02 — Dataset Preparation

> **Copilot Task:** Verify FSL-105 and WLASL folder layouts, then write `build_dataset.py` that produces train/val/test splits.

---

## Step 2.1 — FSL-105 Expected Folder Layout

Your `DATASET/FSL-105/` should match this structure. Each class is a folder; each video is inside it.

```
DATASET/FSL-105/
├── ako/                    # FSL gloss class name
│   ├── ako_001.mp4
│   ├── ako_002.mp4
│   └── ...                 # ~20 videos per class
├── araw/
│   ├── araw_001.mp4
│   └── ...
├── bahay/
└── ... (105 classes total)
```

> **If your layout is different** (e.g., flat files with class names in filenames), you must normalize it. Run this script to check:

```python
# HFA-SLR-GCN/Code/data/verify_dataset.py
import os
from pathlib import Path

dataset_root = Path("DATASET/FSL-105")
classes = [d for d in dataset_root.iterdir() if d.is_dir()]
print(f"Total classes found: {len(classes)}")

issues = []
for cls in classes:
    videos = list(cls.glob("*.mp4")) + list(cls.glob("*.avi")) + list(cls.glob("*.mov"))
    if len(videos) < 10:
        issues.append(f"  ⚠️  {cls.name}: only {len(videos)} videos")
    else:
        print(f"  ✅ {cls.name}: {len(videos)} videos")

if issues:
    print("\nClasses with low video counts:")
    for i in issues:
        print(i)
else:
    print("\n✅ All classes have sufficient videos.")
```

```bash
python HFA-SLR-GCN/Code/data/verify_dataset.py
```

---

## Step 2.2 — WLASL Expected Folder Layout

```
DATASET/WLASL/
├── videos/
│   ├── book/
│   │   ├── 65539.mp4
│   │   └── ...
│   ├── drink/
│   └── ... (2000 or 300 classes depending on split)
└── WLASL_v0.3.json          # Official metadata file
```

> The HA-SLR-GCN baseline was tested on WLASL-2000. For pre-training you can use **WLASL-300** (smaller) if GPU memory is limited.

---

## Step 2.3 — Create Dataset Split File

Write `HFA-SLR-GCN/Code/data/build_dataset.py`:

```python
# HFA-SLR-GCN/Code/data/build_dataset.py
"""
Creates train/val/test split CSVs from the raw FSL-105 video folder.
Split ratio: 70% train, 15% val, 15% test (stratified by class).
"""

import os
import csv
import random
from pathlib import Path
from sklearn.model_selection import train_test_split

def build_splits(
    dataset_root: str = "DATASET/FSL-105",
    output_dir: str = "DATASET/FSL-105-splits",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
):
    random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    dataset_root = Path(dataset_root)
    classes = sorted([d.name for d in dataset_root.iterdir() if d.is_dir()])

    # Build class-to-index mapping
    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}

    # Save label map
    with open(os.path.join(output_dir, "label_map.txt"), "w") as f:
        for cls, idx in class_to_idx.items():
            f.write(f"{idx}\t{cls}\n")
    print(f"Saved label map: {len(class_to_idx)} classes")

    all_samples = []
    for cls in classes:
        cls_dir = dataset_root / cls
        videos = (
            list(cls_dir.glob("*.mp4"))
            + list(cls_dir.glob("*.avi"))
            + list(cls_dir.glob("*.mov"))
        )
        for v in videos:
            all_samples.append((str(v), class_to_idx[cls], cls))

    # Stratified split
    paths = [s[0] for s in all_samples]
    labels = [s[1] for s in all_samples]
    class_names = [s[2] for s in all_samples]

    train_paths, temp_paths, train_labels, temp_labels, train_cls, temp_cls = (
        train_test_split(paths, labels, class_names,
                         test_size=(1 - train_ratio), random_state=seed, stratify=labels)
    )
    val_ratio_adjusted = val_ratio / (1 - train_ratio)
    val_paths, test_paths, val_labels, test_labels, _, _ = (
        train_test_split(temp_paths, temp_labels, temp_cls,
                         test_size=(1 - val_ratio_adjusted), random_state=seed, stratify=temp_labels)
    )

    def write_split(name, paths, labels):
        filepath = os.path.join(output_dir, f"{name}.csv")
        with open(filepath, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["video_path", "label"])
            for p, l in zip(paths, labels):
                writer.writerow([p, l])
        print(f"Saved {name}.csv — {len(paths)} samples")

    write_split("train", train_paths, train_labels)
    write_split("val", val_paths, val_labels)
    write_split("test", test_paths, test_labels)

    print(f"\nSplit complete:")
    print(f"  Train: {len(train_paths)} ({len(train_paths)/len(all_samples)*100:.1f}%)")
    print(f"  Val:   {len(val_paths)} ({len(val_paths)/len(all_samples)*100:.1f}%)")
    print(f"  Test:  {len(test_paths)} ({len(test_paths)/len(all_samples)*100:.1f}%)")

if __name__ == "__main__":
    build_splits()
```

Run it:
```bash
python HFA-SLR-GCN/Code/data/build_dataset.py
```

This creates:
```
DATASET/FSL-105-splits/
├── label_map.txt       # idx → class name
├── train.csv
├── val.csv
└── test.csv
```

---

## Step 2.4 — Understand the Skeleton Output Format

After landmark extraction (Guide 03), each video becomes a `.npy` file with shape:
```
(C, T, N)
where:
  C = 3    (x, y, z coordinates)
  T = 150  (frame sequence length, padded/cropped)
  N = 69   (49 hand+body nodes + 20 facial nodes)
```

The **69 nodes** are ordered as:
```
Nodes 0–6:   Upper body (7 nodes: nose, shoulders, elbows, wrists, hips)
Nodes 7–27:  Left hand (21 keypoints, MediaPipe order)
Nodes 28–48: Right hand (21 keypoints, MediaPipe order)
Nodes 49–68: Face NMS (20 selected facial keypoints)
```

---

## Checklist Before Moving to Guide 03

- [ ] `DATASET/FSL-105/` has 105 class folders
- [ ] Each class folder has video files (`.mp4`, `.avi`, or `.mov`)
- [ ] `verify_dataset.py` shows all classes have ≥10 videos
- [ ] `build_dataset.py` created `train.csv`, `val.csv`, `test.csv`
- [ ] `label_map.txt` has exactly 105 entries

➡️ **Next: [03_landmark_extraction.md](03_landmark_extraction.md)**
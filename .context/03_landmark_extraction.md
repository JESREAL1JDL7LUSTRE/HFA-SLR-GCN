# 03 — Landmark Extraction (MediaPipe Holistic)

> **Copilot Task:** Write `extract_landmarks.py`. This is the most critical data pipeline step. It converts raw `.mp4` videos into `.npy` skeleton arrays of shape `(3, 150, 69)`.

---

## What We Extract

| Region | Tool | Count | Node IDs |
|--------|------|-------|----------|
| Upper body | MediaPipe Pose | 7 | 0–6 |
| Left hand | MediaPipe Hands | 21 | 7–27 |
| Right hand | MediaPipe Hands | 21 | 28–48 |
| Face NMS | MediaPipe FaceMesh | 20 | 49–68 |

### The 20 Selected Facial Nodes

These are the MediaPipe FaceMesh indices that correspond to grammatically meaningful NMS regions:

```python
FACE_NMS_INDICES = [
    # Mouth region (8 nodes) — most discriminative per Pham & Avramidis (2025)
    61,   # left mouth corner
    291,  # right mouth corner
    13,   # upper lip center
    14,   # lower lip center
    78,   # upper lip left
    308,  # upper lip right
    95,   # lower lip left
    324,  # lower lip right

    # Eyebrows (6 nodes)
    70,   # left brow inner
    63,   # left brow outer
    105,  # left brow mid
    300,  # right brow inner
    293,  # right brow outer
    334,  # right brow mid

    # Eye corners (4 nodes)
    33,   # left eye inner
    133,  # left eye outer
    362,  # right eye inner
    263,  # right eye outer

    # Head orientation references (2 nodes)
    1,    # nose tip
    152,  # chin
]
# Total: 20 nodes
```

### The 7 Upper Body Nodes (from MediaPipe Pose)

```python
BODY_INDICES = [
    0,   # nose
    11,  # left shoulder
    12,  # right shoulder
    13,  # left elbow
    14,  # right elbow
    15,  # left wrist
    16,  # right wrist
]
```

---

## Step 3.1 — Write `extract_landmarks.py`

Create `HFA-SLR-GCN/Code/data/extract_landmarks.py`:

```python
# HFA-SLR-GCN/Code/data/extract_landmarks.py
"""
Extracts 3D skeleton landmarks from FSL-105 videos using MediaPipe Holistic.

Output per video: numpy array of shape (3, T_max, N_total)
  - 3       = x, y, z channels
  - T_max   = 150 frames (padded by repetition / cropped)
  - N_total = 69 nodes (7 body + 21L hand + 21R hand + 20 face)
"""

import os
import csv
import numpy as np
import cv2
import mediapipe as mp
from pathlib import Path
from tqdm import tqdm

# ─── Constants ────────────────────────────────────────────────────────────────
T_MAX = 150          # fixed sequence length
N_BODY = 7           # upper body keypoints
N_HAND = 21          # per hand
N_FACE = 20          # selected facial NMS nodes
N_TOTAL = N_BODY + N_HAND * 2 + N_FACE   # = 69

BODY_INDICES = [0, 11, 12, 13, 14, 15, 16]

FACE_NMS_INDICES = [
    61, 291, 13, 14, 78, 308, 95, 324,   # mouth (8)
    70, 63, 105, 300, 293, 334,           # eyebrows (6)
    33, 133, 362, 263,                    # eye corners (4)
    1, 152,                               # nose tip, chin (2)
]

# Node ordering in the output array:
# [0:7]   = body
# [7:28]  = left hand
# [28:49] = right hand
# [49:69] = face NMS

def extract_from_video(video_path: str, holistic) -> np.ndarray | None:
    """
    Processes a single video file and returns array of shape (3, T, N_TOTAL).
    Returns None if video cannot be read.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    frames_data = []  # list of (3, N_TOTAL) arrays, one per frame

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # MediaPipe requires RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(frame_rgb)

        # Shape: (3, N_TOTAL)
        frame_skeleton = np.zeros((3, N_TOTAL), dtype=np.float32)

        # ── Body ──────────────────────────────────────────────────────────
        if results.pose_landmarks:
            lms = results.pose_landmarks.landmark
            for local_idx, body_idx in enumerate(BODY_INDICES):
                lm = lms[body_idx]
                frame_skeleton[:, local_idx] = [lm.x, lm.y, lm.z]

        # ── Left Hand ─────────────────────────────────────────────────────
        if results.left_hand_landmarks:
            for i, lm in enumerate(results.left_hand_landmarks.landmark):
                frame_skeleton[:, N_BODY + i] = [lm.x, lm.y, lm.z]

        # ── Right Hand ────────────────────────────────────────────────────
        if results.right_hand_landmarks:
            for i, lm in enumerate(results.right_hand_landmarks.landmark):
                frame_skeleton[:, N_BODY + N_HAND + i] = [lm.x, lm.y, lm.z]

        # ── Face NMS ──────────────────────────────────────────────────────
        if results.face_landmarks:
            face_lms = results.face_landmarks.landmark
            for local_idx, face_idx in enumerate(FACE_NMS_INDICES):
                lm = face_lms[face_idx]
                frame_skeleton[:, N_BODY + N_HAND * 2 + local_idx] = [lm.x, lm.y, lm.z]

        frames_data.append(frame_skeleton)

    cap.release()

    if len(frames_data) == 0:
        return None

    # Stack: (T, 3, N_TOTAL) → transpose to (3, T, N_TOTAL)
    skeleton_seq = np.stack(frames_data, axis=0)  # (T, 3, N)
    skeleton_seq = skeleton_seq.transpose(1, 0, 2)  # (3, T, N)

    # Pad or crop to T_MAX
    T = skeleton_seq.shape[1]
    if T < T_MAX:
        # Repeat frames cyclically until T_MAX
        reps = (T_MAX // T) + 1
        skeleton_seq = np.tile(skeleton_seq, (1, reps, 1))[:, :T_MAX, :]
    else:
        skeleton_seq = skeleton_seq[:, :T_MAX, :]

    return skeleton_seq   # (3, T_MAX, N_TOTAL)


def extract_all(
    split_csv: str,
    output_dir: str,
    model_complexity: int = 1,
):
    """
    Reads a split CSV and extracts landmarks for every video.

    Args:
        split_csv:        path to train.csv / val.csv / test.csv
        output_dir:       where to save .npy files
        model_complexity: MediaPipe complexity 0/1/2 (1 = default, good balance)
    """
    os.makedirs(output_dir, exist_ok=True)

    # Load CSV
    samples = []
    with open(split_csv) as f:
        reader = csv.DictReader(f)
        for row in reader:
            samples.append((row["video_path"], int(row["label"])))

    mp_holistic = mp.solutions.holistic
    holistic = mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=model_complexity,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    failed = []
    for video_path, label in tqdm(samples, desc=f"Extracting {split_csv}"):
        # Build output path: preserve class/filename structure
        rel = Path(video_path).relative_to("DATASET/FSL-105")
        out_path = Path(output_dir) / rel.with_suffix(".npy")
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if out_path.exists():
            continue  # skip already processed

        skeleton = extract_from_video(str(video_path), holistic)

        if skeleton is None:
            print(f"\n  ⚠️  Failed: {video_path}")
            failed.append(video_path)
            continue

        # Save label alongside skeleton in same .npy (structured array)
        # Actually, save skeleton + label as a dict
        np.save(str(out_path), skeleton)

        # Save label to a companion .txt file
        label_path = out_path.with_suffix(".txt")
        label_path.write_text(str(label))

    holistic.close()

    print(f"\nExtraction complete. Failed: {len(failed)}/{len(samples)}")
    if failed:
        with open(os.path.join(output_dir, "failed.txt"), "w") as f:
            f.write("\n".join(failed))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--splits_dir", default="DATASET/FSL-105-splits",
                        help="Directory containing train/val/test CSVs")
    parser.add_argument("--output_dir", default="DATASET/FSL-105-skeleton",
                        help="Where to save .npy skeleton files")
    parser.add_argument("--model_complexity", type=int, default=1)
    args = parser.parse_args()

    for split in ["train", "val", "test"]:
        csv_path = os.path.join(args.splits_dir, f"{split}.csv")
        out = os.path.join(args.output_dir, split)
        if os.path.exists(csv_path):
            extract_all(csv_path, out, args.model_complexity)
```

---

## Step 3.2 — Run Extraction

```bash
python HFA-SLR-GCN/Code/data/extract_landmarks.py \
  --splits_dir DATASET/FSL-105-splits \
  --output_dir DATASET/FSL-105-skeleton \
  --model_complexity 1
```

> ⏱️ **Time estimate:** ~1–3 seconds per video. With 105 classes × 20 videos = 2100 videos, expect **35–105 minutes** total. Run overnight if needed.

---

## Step 3.3 — Build Multi-Stream Arrays

Once all `.npy` files are extracted, build the bone stream data.  
Create `HFA-SLR-GCN/Code/data/build_streams.py`:

```python
# HFA-SLR-GCN/Code/data/build_streams.py
"""
From joint stream .npy files, compute bone vectors.
Bone vector for each pair = child_joint - parent_joint.

Saves:
  - joint/  (just copied from skeleton dir)
  - bone/   (bone vector array, same shape as joint)
"""

import os
import numpy as np
from pathlib import Path
from tqdm import tqdm

# Parent map for the 49 hand+body nodes (0-indexed)
# Body skeleton connections
BODY_PARENTS = {
    1: 0,   # left shoulder  → nose
    2: 0,   # right shoulder → nose
    3: 1,   # left elbow     → left shoulder
    4: 2,   # right elbow    → right shoulder
    5: 3,   # left wrist     → left elbow
    6: 4,   # right wrist    → right elbow
}

# Left hand parents (nodes 7–27): MediaPipe hand topology
# Wrist = node 7 (offset), fingers branch from wrist
LEFT_HAND_OFFSET = 7
RIGHT_HAND_OFFSET = 28

HAND_PARENTS_LOCAL = {
    # Thumb
    1: 0, 2: 1, 3: 2, 4: 3,
    # Index
    5: 0, 6: 5, 7: 6, 8: 7,
    # Middle
    9: 0, 10: 9, 11: 10, 12: 11,
    # Ring
    13: 0, 14: 13, 15: 14, 16: 15,
    # Pinky
    17: 0, 18: 17, 19: 18, 20: 19,
}

# Face connections (nodes 49–68): chain mouth, brows, etc.
FACE_OFFSET = 49
FACE_PARENTS_LOCAL = {
    1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6,   # mouth ring
    8: 0, 9: 8, 10: 9,                              # left brow
    11: 0, 12: 11, 13: 12,                          # right brow
    14: 0, 15: 14,                                   # left eye
    16: 0, 17: 16,                                   # right eye
    18: 0, 19: 18,                                   # nose/chin
}

def build_parent_map():
    parents = {}
    # body
    parents.update(BODY_PARENTS)
    # left hand
    for child_local, par_local in HAND_PARENTS_LOCAL.items():
        parents[LEFT_HAND_OFFSET + child_local] = LEFT_HAND_OFFSET + par_local
    # right hand
    for child_local, par_local in HAND_PARENTS_LOCAL.items():
        parents[RIGHT_HAND_OFFSET + child_local] = RIGHT_HAND_OFFSET + par_local
    # face
    for child_local, par_local in FACE_PARENTS_LOCAL.items():
        parents[FACE_OFFSET + child_local] = FACE_OFFSET + par_local
    return parents

PARENT_MAP = build_parent_map()

def joint_to_bone(joint: np.ndarray) -> np.ndarray:
    """
    joint: (3, T, N)
    returns bone: (3, T, N) where bone[:, :, i] = joint[:, :, i] - joint[:, :, parent[i]]
    """
    bone = np.zeros_like(joint)
    for child, parent in PARENT_MAP.items():
        bone[:, :, child] = joint[:, :, child] - joint[:, :, parent]
    # root nodes have no parent; bone vector stays 0
    return bone


def process_split(split_dir: str, out_joint: str, out_bone: str):
    split_dir = Path(split_dir)
    out_joint = Path(out_joint)
    out_bone = Path(out_bone)

    npy_files = list(split_dir.rglob("*.npy"))
    for npy_path in tqdm(npy_files, desc=f"Building streams for {split_dir.name}"):
        rel = npy_path.relative_to(split_dir)

        # Joint: just copy
        j_out = out_joint / rel
        j_out.parent.mkdir(parents=True, exist_ok=True)
        joint = np.load(str(npy_path))
        if not j_out.exists():
            np.save(str(j_out), joint)

        # Bone: compute
        b_out = out_bone / rel
        b_out.parent.mkdir(parents=True, exist_ok=True)
        if not b_out.exists():
            bone = joint_to_bone(joint)
            np.save(str(b_out), bone)

        # Copy label file
        lbl_src = npy_path.with_suffix(".txt")
        if lbl_src.exists():
            for dest_dir in [out_joint, out_bone]:
                lbl_dst = dest_dir / rel.with_suffix(".txt")
                lbl_dst.parent.mkdir(parents=True, exist_ok=True)
                if not lbl_dst.exists():
                    lbl_dst.write_text(lbl_src.read_text())


if __name__ == "__main__":
    base = "DATASET/FSL-105-skeleton"
    out_base = "DATASET/FSL-105-processed"

    for split in ["train", "val", "test"]:
        process_split(
            split_dir=f"{base}/{split}",
            out_joint=f"{out_base}/joint/{split}",
            out_bone=f"{out_base}/bone/{split}",
        )
    print("Done! Multi-stream data ready.")
```

```bash
python HFA-SLR-GCN/Code/data/build_streams.py
```

Expected output structure:
```
DATASET/FSL-105-processed/
├── joint/
│   ├── train/  ← (3, 150, 69) joint arrays
│   ├── val/
│   └── test/
└── bone/
    ├── train/  ← (3, 150, 69) bone vector arrays
    ├── val/
    └── test/
```

---

## Step 3.4 — Validate Extracted Data

```python
# Quick sanity check — run interactively
import numpy as np
from pathlib import Path

sample = np.load("DATASET/FSL-105-processed/joint/train/ako/ako_001.npy")
print(f"Shape: {sample.shape}")    # Should be (3, 150, 69)
print(f"Min: {sample.min():.4f}, Max: {sample.max():.4f}")  # Should be ~0.0–1.0
print(f"Non-zero frames: {(sample.sum(axis=(0,2)) != 0).sum()}")  # Most frames should be non-zero
```

---

## Checklist Before Moving to Guide 04

- [ ] All videos processed without errors (check `failed.txt`)
- [ ] `.npy` files exist in `DATASET/FSL-105-skeleton/`
- [ ] Multi-stream build done: `joint/` and `bone/` directories exist
- [ ] Sample `.npy` shape is `(3, 150, 69)`
- [ ] Values are in reasonable range (coordinates ~0–1 for x,y; ~-0.5–0.5 for z)

➡️ **Next: [04_graph_construction.md](04_graph_construction.md)**
"""
Extracts 3D skeleton landmarks from FSL-105 videos using MediaPipe Holistic.

Output per video: numpy array of shape (3, T_max, N_total)
  - 3       = x, y, z channels
  - T_max   = 150 frames (padded by repetition / cropped)
  - N_total = 69 nodes (7 body + 21L hand + 21R hand + 20 face)
"""

import argparse
import csv
import os
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from tqdm import tqdm

# Constants
T_MAX = 150
N_BODY = 7
N_HAND = 21
N_FACE = 20
N_TOTAL = N_BODY + (N_HAND * 2) + N_FACE

BODY_INDICES = [0, 11, 12, 13, 14, 15, 16]

FACE_NMS_INDICES = [
    61, 291, 13, 14, 78, 308, 95, 324,
    70, 63, 105, 300, 293, 334,
    33, 133, 362, 263,
    1, 152,
]


def extract_from_video(video_path: str, holistic) -> Optional[np.ndarray]:
    """Process one video and return (3, T_MAX, 69) or None on failure."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    frames_data: List[np.ndarray] = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(frame_rgb)

        frame_skeleton = np.zeros((3, N_TOTAL), dtype=np.float32)

        if results.pose_landmarks:
            lms = results.pose_landmarks.landmark
            for local_idx, body_idx in enumerate(BODY_INDICES):
                lm = lms[body_idx]
                frame_skeleton[:, local_idx] = [lm.x, lm.y, lm.z]

        if results.left_hand_landmarks:
            for i, lm in enumerate(results.left_hand_landmarks.landmark):
                frame_skeleton[:, N_BODY + i] = [lm.x, lm.y, lm.z]

        if results.right_hand_landmarks:
            for i, lm in enumerate(results.right_hand_landmarks.landmark):
                frame_skeleton[:, N_BODY + N_HAND + i] = [lm.x, lm.y, lm.z]

        if results.face_landmarks:
            face_lms = results.face_landmarks.landmark
            for local_idx, face_idx in enumerate(FACE_NMS_INDICES):
                lm = face_lms[face_idx]
                frame_skeleton[:, N_BODY + (N_HAND * 2) + local_idx] = [lm.x, lm.y, lm.z]

        frames_data.append(frame_skeleton)

    cap.release()

    if not frames_data:
        return None

    skeleton_seq = np.stack(frames_data, axis=0).transpose(1, 0, 2)

    t = skeleton_seq.shape[1]
    if t < T_MAX:
        reps = (T_MAX // t) + 1
        skeleton_seq = np.tile(skeleton_seq, (1, reps, 1))[:, :T_MAX, :]
    else:
        skeleton_seq = skeleton_seq[:, :T_MAX, :]

    return skeleton_seq


def load_samples(split_csv: str, max_samples: int = 0) -> List[Tuple[str, int]]:
    samples: List[Tuple[str, int]] = []
    with open(split_csv, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            samples.append((row["video_path"], int(row["label"])))

    if max_samples > 0:
        return samples[:max_samples]
    return samples


def resolve_relative_video_path(video_path: str, dataset_root: Path) -> Path:
    vp = Path(video_path)
    if vp.is_absolute():
        return vp.relative_to(dataset_root)
    return vp


def extract_all(
    split_csv: str,
    output_dir: str,
    dataset_root: str = "DATASET/FSL-105",
    model_complexity: int = 1,
    max_samples: int = 0,
) -> None:
    os.makedirs(output_dir, exist_ok=True)

    samples = load_samples(split_csv, max_samples=max_samples)
    dataset_root_path = Path(dataset_root).resolve()

    mp_holistic = mp.solutions.holistic
    holistic = mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=model_complexity,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    failed: List[str] = []

    for video_path, label in tqdm(samples, desc=f"Extracting {Path(split_csv).name}"):
        rel = resolve_relative_video_path(video_path, dataset_root_path)
        out_path = Path(output_dir) / rel.with_suffix(".npy")
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if out_path.exists():
            continue

        skeleton = extract_from_video(video_path, holistic)
        if skeleton is None:
            failed.append(video_path)
            continue

        np.save(str(out_path), skeleton)
        out_path.with_suffix(".txt").write_text(str(label), encoding="utf-8")

    holistic.close()

    print(f"\nExtraction complete for {Path(split_csv).name}. Failed: {len(failed)}/{len(samples)}")
    if failed:
        failed_path = Path(output_dir) / "failed.txt"
        failed_path.write_text("\n".join(failed), encoding="utf-8")
        print(f"Failed paths written to: {failed_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract MediaPipe landmarks into (3,150,69) skeleton arrays")
    parser.add_argument("--splits_dir", default="DATASET/FSL-105-splits", help="Directory containing train/val/test CSVs")
    parser.add_argument("--output_dir", default="DATASET/FSL-105-skeleton", help="Output root for extracted .npy files")
    parser.add_argument("--dataset_root", default="DATASET/FSL-105", help="FSL dataset root path")
    parser.add_argument("--model_complexity", type=int, default=1, choices=[0, 1, 2])
    parser.add_argument("--max_samples", type=int, default=0, help="Optional cap per split for smoke testing")
    args = parser.parse_args()

    for split in ["train", "val", "test"]:
        csv_path = Path(args.splits_dir) / f"{split}.csv"
        out = Path(args.output_dir) / split
        if csv_path.exists():
            extract_all(
                split_csv=str(csv_path),
                output_dir=str(out),
                dataset_root=args.dataset_root,
                model_complexity=args.model_complexity,
                max_samples=args.max_samples,
            )


if __name__ == "__main__":
    main()

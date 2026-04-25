"""
From joint stream .npy files, compute bone vectors.
Bone vector for each pair = child_joint - parent_joint.

Saves:
  - joint/  (copied from skeleton dir)
  - bone/   (bone vector array, same shape as joint)
"""

from pathlib import Path

import numpy as np
from tqdm import tqdm

BODY_PARENTS = {
    1: 0,
    2: 0,
    3: 1,
    4: 2,
    5: 3,
    6: 4,
}

LEFT_HAND_OFFSET = 7
RIGHT_HAND_OFFSET = 28

HAND_PARENTS_LOCAL = {
    1: 0, 2: 1, 3: 2, 4: 3,
    5: 0, 6: 5, 7: 6, 8: 7,
    9: 0, 10: 9, 11: 10, 12: 11,
    13: 0, 14: 13, 15: 14, 16: 15,
    17: 0, 18: 17, 19: 18, 20: 19,
}

FACE_OFFSET = 49
FACE_PARENTS_LOCAL = {
    1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6,
    8: 0, 9: 8, 10: 9,
    11: 0, 12: 11, 13: 12,
    14: 0, 15: 14,
    16: 0, 17: 16,
    18: 0, 19: 18,
}


def build_parent_map():
    parents = {}
    parents.update(BODY_PARENTS)

    for child_local, par_local in HAND_PARENTS_LOCAL.items():
        parents[LEFT_HAND_OFFSET + child_local] = LEFT_HAND_OFFSET + par_local

    for child_local, par_local in HAND_PARENTS_LOCAL.items():
        parents[RIGHT_HAND_OFFSET + child_local] = RIGHT_HAND_OFFSET + par_local

    for child_local, par_local in FACE_PARENTS_LOCAL.items():
        parents[FACE_OFFSET + child_local] = FACE_OFFSET + par_local

    return parents


PARENT_MAP = build_parent_map()


def joint_to_bone(joint: np.ndarray) -> np.ndarray:
    """
    joint: (3, T, N)
    returns bone: (3, T, N)
    """
    bone = np.zeros_like(joint)
    for child, parent in PARENT_MAP.items():
        bone[:, :, child] = joint[:, :, child] - joint[:, :, parent]
    return bone


def process_split(split_dir: str, out_joint: str, out_bone: str) -> None:
    split_dir_path = Path(split_dir)
    out_joint_path = Path(out_joint)
    out_bone_path = Path(out_bone)

    if not split_dir_path.exists():
        return

    npy_files = list(split_dir_path.rglob("*.npy"))
    for npy_path in tqdm(npy_files, desc=f"Building streams for {split_dir_path.name}"):
        rel = npy_path.relative_to(split_dir_path)

        joint = np.load(str(npy_path))

        j_out = out_joint_path / rel
        j_out.parent.mkdir(parents=True, exist_ok=True)
        if not j_out.exists():
            np.save(str(j_out), joint)

        b_out = out_bone_path / rel
        b_out.parent.mkdir(parents=True, exist_ok=True)
        if not b_out.exists():
            bone = joint_to_bone(joint)
            np.save(str(b_out), bone)

        lbl_src = npy_path.with_suffix(".txt")
        if lbl_src.exists():
            for dest_dir in (out_joint_path, out_bone_path):
                lbl_dst = dest_dir / rel.with_suffix(".txt")
                lbl_dst.parent.mkdir(parents=True, exist_ok=True)
                if not lbl_dst.exists():
                    lbl_dst.write_text(lbl_src.read_text(encoding="utf-8"), encoding="utf-8")


def main() -> None:
    base = Path("DATASET/FSL-105-skeleton")
    out_base = Path("DATASET/FSL-105-processed")

    for split in ("train", "val", "test"):
        process_split(
            split_dir=str(base / split),
            out_joint=str(out_base / "joint" / split),
            out_bone=str(out_base / "bone" / split),
        )

    print("Done! Multi-stream data ready.")


if __name__ == "__main__":
    main()

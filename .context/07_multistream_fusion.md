# 07 — Multi-Stream Feature Fusion

> **Copilot Task:** Implement the `fusion.py` module and the augmentation pipeline. This guide also defines how the three streams (joint, bone, facial) are prepared and fused.

---

## Why Intermediate Feature-Level Fusion?

| Fusion Type | Pros | Cons |
|---|---|---|
| **Early fusion** (concat inputs) | Simple | Feature dilution — hand/face scales differ |
| **Late fusion** (avg scores) | Easy | Loses cross-stream interactions |
| **Intermediate** (learned weights on features) | Best of both | Slightly more complex |

This study uses **adaptive intermediate fusion** — the pruned feature maps from each stream are passed through a learned weighted sum before final classification.

---

## Step 7.1 — Write `fusion.py`

Create `HFA-SLR-GCN/Code/model/fusion.py`:

```python
# HFA-SLR-GCN/Code/model/fusion.py
"""
Multi-stream adaptive fusion module.

Receives softmax score vectors from three streams:
  - s_joint:  (N, num_classes)
  - s_bone:   (N, num_classes)
  - s_face:   (N, num_classes)

Fusion strategies:
  max      - max pool across streams
  avg      - equal weight average
  adaptive - learned linear combination
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaxFusion(nn.Module):
    def forward(self, s_joint, s_bone, s_face):
        return torch.stack([s_joint, s_bone, s_face], dim=0).max(dim=0).values


class AvgFusion(nn.Module):
    def forward(self, s_joint, s_bone, s_face):
        return (s_joint + s_bone + s_face) / 3.0


class AdaptiveFusion(nn.Module):
    """
    Learns per-class weights for each stream.
    Initialized to equal weighting (1/3 each).

    Per Song et al. (2025), adaptive fusion consistently outperforms
    both max and average fusion by ~0.1–0.15%.
    """

    def __init__(self, num_classes: int):
        super().__init__()
        # Learnable stream weights: concat → linear → output
        self.fc = nn.Linear(num_classes * 3, num_classes)

        # Initialize to approximate equal-weight average
        with torch.no_grad():
            self.fc.weight.fill_(0.0)
            # Set weights so initial output ≈ (s1+s2+s3)/3
            for i in range(num_classes):
                self.fc.weight[i, i] = 1/3
                self.fc.weight[i, num_classes + i] = 1/3
                self.fc.weight[i, num_classes * 2 + i] = 1/3
            self.fc.bias.fill_(0.0)

    def forward(self, s_joint, s_bone, s_face):
        combined = torch.cat([s_joint, s_bone, s_face], dim=-1)
        return self.fc(combined)


def get_fusion(fusion_type: str, num_classes: int) -> nn.Module:
    if fusion_type == "max":
        return MaxFusion()
    elif fusion_type == "avg":
        return AvgFusion()
    elif fusion_type == "adaptive":
        return AdaptiveFusion(num_classes)
    else:
        raise ValueError(f"Unknown fusion type: {fusion_type}. Choose max/avg/adaptive.")
```

---

## Step 7.2 — Data Augmentation Pipeline

Create `HFA-SLR-GCN/Code/data/augment.py`:

```python
# HFA-SLR-GCN/Code/data/augment.py
"""
Spatial data augmentation for skeleton sequences.

Applied ONLY during training (not val/test).

Augmentation techniques:
  1. Horizontal flip    — simulates left-handed signers
  2. Frame shift        — temporal offset variation
  3. Scaling            — simulates signer distance from camera
  4. Random crop        — selects a 100-frame clip from 150 frames
"""

import numpy as np
import random


# ─── Horizontal Flip ──────────────────────────────────────────────────────────

# Mirror node pairs (left ↔ right)
# Body node swaps
BODY_FLIP_PAIRS = [(1, 2), (3, 4), (5, 6)]   # shoulders, elbows, wrists

# Hand flip: swap entire left hand and right hand blocks
LEFT_HAND = list(range(7, 28))
RIGHT_HAND = list(range(28, 49))

# Face flip pairs (local indices within the 20 face nodes)
FACE_FLIP_PAIRS = [
    (0, 1),    # left mouth corner ↔ right mouth corner
    (4, 5),    # upper lip left ↔ upper lip right
    (6, 7),    # lower lip left ↔ lower lip right
    (8, 11),   # left brow inner ↔ right brow inner
    (9, 12),   # left brow outer ↔ right brow outer
    (10, 13),  # left brow mid ↔ right brow mid
    (14, 16),  # left eye inner ↔ right eye inner
    (15, 17),  # left eye outer ↔ right eye outer
]
FACE_OFFSET = 49


def horizontal_flip(skeleton: np.ndarray, prob: float = 0.5) -> np.ndarray:
    """
    skeleton: (3, T, N)  — C=3 (x,y,z), T=frames, N=69 nodes
    Flips x-coordinates and swaps symmetric joints.
    """
    if random.random() > prob:
        return skeleton

    sk = skeleton.copy()

    # Flip x-axis (channel 0): x → 1 - x
    sk[0] = 1.0 - sk[0]

    # Swap body symmetric pairs
    for i, j in BODY_FLIP_PAIRS:
        sk[:, :, i], sk[:, :, j] = sk[:, :, j].copy(), sk[:, :, i].copy()

    # Swap left and right hand blocks
    left_data = sk[:, :, LEFT_HAND].copy()
    right_data = sk[:, :, RIGHT_HAND].copy()
    sk[:, :, LEFT_HAND] = right_data
    sk[:, :, RIGHT_HAND] = left_data

    # Swap facial symmetric pairs
    for local_i, local_j in FACE_FLIP_PAIRS:
        gi = FACE_OFFSET + local_i
        gj = FACE_OFFSET + local_j
        sk[:, :, gi], sk[:, :, gj] = sk[:, :, gj].copy(), sk[:, :, gi].copy()

    return sk


# ─── Frame Shifting ───────────────────────────────────────────────────────────

def frame_shift(skeleton: np.ndarray, max_shift: int = 15) -> np.ndarray:
    """
    Randomly shifts the temporal sequence by up to max_shift frames.
    skeleton: (3, T, N)
    """
    T = skeleton.shape[1]
    shift = random.randint(-max_shift, max_shift)
    if shift == 0:
        return skeleton

    sk = np.zeros_like(skeleton)
    if shift > 0:
        sk[:, shift:, :] = skeleton[:, :T - shift, :]
        sk[:, :shift, :] = skeleton[:, :1, :]  # pad with first frame
    else:
        sk[:, :T + shift, :] = skeleton[:, -shift:, :]
        sk[:, T + shift:, :] = skeleton[:, -1:, :]  # pad with last frame

    return sk


# ─── Scaling ──────────────────────────────────────────────────────────────────

def random_scale(skeleton: np.ndarray,
                 scale_range: tuple = (0.85, 1.15)) -> np.ndarray:
    """
    Randomly scales x, y coordinates to simulate distance variation.
    skeleton: (3, T, N)
    """
    sx = random.uniform(*scale_range)
    sy = random.uniform(*scale_range)
    sk = skeleton.copy()
    sk[0] = sk[0] * sx   # x channel
    sk[1] = sk[1] * sy   # y channel
    return sk.clip(0.0, 1.0)


# ─── Random Crop ──────────────────────────────────────────────────────────────

def random_crop(skeleton: np.ndarray, crop_len: int = 100) -> np.ndarray:
    """
    Randomly crops a clip of length crop_len from the full sequence.
    skeleton: (3, T, N)
    Returns: (3, crop_len, N)
    """
    T = skeleton.shape[1]
    if T <= crop_len:
        # Pad if too short
        reps = (crop_len // T) + 1
        sk = np.tile(skeleton, (1, reps, 1))[:, :crop_len, :]
        return sk

    start = random.randint(0, T - crop_len)
    return skeleton[:, start:start + crop_len, :]


# ─── Normalize ────────────────────────────────────────────────────────────────

def normalize_to_origin(skeleton: np.ndarray) -> np.ndarray:
    """
    Centers the skeleton by subtracting the mean position of the
    nose node (node 0) from all joint positions per frame.
    """
    # Nose is at node index 0
    origin = skeleton[:, :, 0:1]   # (3, T, 1)
    return skeleton - origin


# ─── Combined Augment Pipeline ────────────────────────────────────────────────

def augment(skeleton: np.ndarray, is_train: bool = True,
            crop_len: int = 100) -> np.ndarray:
    """
    Full augmentation pipeline.

    Args:
        skeleton: (3, T, N)  raw extracted skeleton
        is_train: apply augmentation only during training
        crop_len: temporal crop length (model input size)

    Returns:
        augmented skeleton: (3, crop_len, N)
    """
    if is_train:
        skeleton = horizontal_flip(skeleton, prob=0.5)
        skeleton = frame_shift(skeleton, max_shift=15)
        skeleton = random_scale(skeleton, scale_range=(0.85, 1.15))

    skeleton = random_crop(skeleton, crop_len=crop_len)
    skeleton = normalize_to_origin(skeleton)
    return skeleton
```

---

## Step 7.3 — Verify Augmentation

```python
# Quick test — run interactively
import numpy as np
from HFA_SLR_GCN.Code.data.augment import augment

# Simulate a skeleton sample
x = np.random.rand(3, 150, 69).astype(np.float32)

# Training augmentation
x_aug = augment(x, is_train=True, crop_len=100)
print(f"Train augmented shape: {x_aug.shape}")   # (3, 100, 69)

# Eval (no augmentation, just crop)
x_eval = augment(x, is_train=False, crop_len=100)
print(f"Eval shape: {x_eval.shape}")              # (3, 100, 69)
```

---

## Checklist Before Moving to Guide 08

- [ ] `fusion.py` exists — all three fusion classes instantiate
- [ ] `get_fusion("adaptive", 105)` returns an `nn.Module`
- [ ] `augment.py` exists — `augment(np.random.rand(3,150,69), is_train=True)` returns `(3, 100, 69)`
- [ ] Horizontal flip correctly swaps left/right hands (verify manually)

➡️ **Next: [08_feeder_and_config.md](08_feeder_and_config.md)**
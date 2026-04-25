# 08 — Feeder (Dataset/DataLoader) and YAML Configs

> **Copilot Task:** Write `feeder.py` (PyTorch Dataset), create all YAML config files for each stream and each experiment.

---

## Step 8.1 — Write `feeder.py`

Create `HFA-SLR-GCN/Code/feeders/feeder.py`:

```python
# HFA-SLR-GCN/Code/feeders/feeder.py
"""
PyTorch Dataset for the HFA-SLR-GCN model.

Loads:
  - joint .npy file: (3, 150, 69)
  - bone  .npy file: (3, 150, 69)  [same path, different subfolder]

Slices out:
  - joint_hand:  x[:, :, 0:49]   → (3, T, 49)
  - bone_hand:   x[:, :, 0:49]   → (3, T, 49)
  - face:        x[:, :, 49:69]  → (3, T, 20)

Applies augmentation and normalization.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from data.augment import augment


class FSLFeeder(Dataset):
    """
    Multi-stream Dataset for FSL-105.

    Args:
        joint_dir:   Directory containing joint .npy files
        bone_dir:    Directory containing bone .npy files
        label_dir:   Directory containing .txt label files
                     (if None, assumed same as joint_dir)
        is_train:    Enable data augmentation
        crop_len:    Temporal crop length (default: 100)
    """

    def __init__(
        self,
        joint_dir: str,
        bone_dir: str,
        label_dir: str = None,
        is_train: bool = True,
        crop_len: int = 100,
    ):
        self.joint_dir = Path(joint_dir)
        self.bone_dir = Path(bone_dir)
        self.label_dir = Path(label_dir) if label_dir else self.joint_dir
        self.is_train = is_train
        self.crop_len = crop_len

        # Collect all sample paths
        self.samples = self._collect_samples()
        print(f"[Feeder] Loaded {len(self.samples)} samples from {joint_dir}")

    def _collect_samples(self):
        samples = []
        for npy_path in sorted(self.joint_dir.rglob("*.npy")):
            rel = npy_path.relative_to(self.joint_dir)
            bone_path = self.bone_dir / rel
            label_path = (self.label_dir / rel).with_suffix(".txt")

            if not bone_path.exists():
                print(f"  ⚠️ Missing bone file: {bone_path}")
                continue
            if not label_path.exists():
                print(f"  ⚠️ Missing label file: {label_path}")
                continue

            label = int(label_path.read_text().strip())
            samples.append((str(npy_path), str(bone_path), label))

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        joint_path, bone_path, label = self.samples[idx]

        # Load arrays: (3, 150, 69)
        joint_raw = np.load(joint_path).astype(np.float32)
        bone_raw = np.load(bone_path).astype(np.float32)

        # Augment joint (bone uses same temporal/flip decisions for consistency)
        # We apply the SAME augmentation to joint and bone for temporal alignment
        joint_aug = augment(joint_raw, is_train=self.is_train,
                            crop_len=self.crop_len)
        bone_aug = augment(bone_raw, is_train=self.is_train,
                           crop_len=self.crop_len)

        # Split streams by node range
        # joint_hand: nodes 0–48 (hand + body)
        # face:       nodes 49–68 (facial NMS)
        joint_hand = joint_aug[:, :, :49]    # (3, crop_len, 49)
        face       = joint_aug[:, :, 49:]    # (3, crop_len, 20)
        bone_hand  = bone_aug[:, :, :49]     # (3, crop_len, 49)

        return (
            torch.from_numpy(joint_hand),   # (3, T, 49)
            torch.from_numpy(bone_hand),    # (3, T, 49)
            torch.from_numpy(face),         # (3, T, 20)
            torch.tensor(label, dtype=torch.long),
        )


def build_dataloaders(cfg: dict):
    """
    Build train, val, test DataLoaders from config dict.

    Expected config keys:
      data.joint_dir_train, data.joint_dir_val, data.joint_dir_test
      data.bone_dir_train, ...
      training.batch_size, training.num_workers
    """
    base = cfg["data"]["base_dir"]

    train_ds = FSLFeeder(
        joint_dir=f"{base}/joint/train",
        bone_dir=f"{base}/bone/train",
        is_train=True,
        crop_len=cfg["data"].get("crop_len", 100),
    )
    val_ds = FSLFeeder(
        joint_dir=f"{base}/joint/val",
        bone_dir=f"{base}/bone/val",
        is_train=False,
        crop_len=cfg["data"].get("crop_len", 100),
    )
    test_ds = FSLFeeder(
        joint_dir=f"{base}/joint/test",
        bone_dir=f"{base}/bone/test",
        is_train=False,
        crop_len=cfg["data"].get("crop_len", 100),
    )

    bs = cfg["training"]["batch_size"]
    nw = cfg["training"].get("num_workers", 4)

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True,
                              num_workers=nw, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=bs, shuffle=False,
                              num_workers=nw, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=bs, shuffle=False,
                              num_workers=nw, pin_memory=True)

    return train_loader, val_loader, test_loader


# ─── Test ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ds = FSLFeeder(
        joint_dir="DATASET/FSL-105-processed/joint/train",
        bone_dir="DATASET/FSL-105-processed/bone/train",
        is_train=True,
        crop_len=100,
    )
    joint, bone, face, label = ds[0]
    print(f"Joint: {joint.shape}")   # (3, 100, 49)
    print(f"Bone:  {bone.shape}")    # (3, 100, 49)
    print(f"Face:  {face.shape}")    # (3, 100, 20)
    print(f"Label: {label}")         # integer 0–104
```

---

## Step 8.2 — Write YAML Configs

Create `HFA-SLR-GCN/Code/config/fsl105_train.yaml`:

```yaml
# HFA-SLR-GCN/Code/config/fsl105_train.yaml
# Main training config for HFA-SLR-GCN on FSL-105

experiment:
  name: "hfa_gcn_fsl105"
  output_dir: "output/fsl105"
  log_dir: "logs/fsl105"
  seed: 42

data:
  base_dir: "DATASET/FSL-105-processed"
  crop_len: 100          # frames per sample (random crop from 150)
  num_classes: 105

model:
  num_classes: 105
  drop_prob: 0.5         # DropGraph probability
  fusion: "adaptive"     # "max" | "avg" | "adaptive"

training:
  phase: "train"         # "train" | "test"
  batch_size: 64
  num_workers: 4
  max_epochs: 500
  early_stop_patience: 50    # stop if val acc doesn't improve for N epochs

optimizer:
  type: "SGD"
  weight_decay: 0.0001       # 1e-4
  momentum: 0.9
  nesterov: true

lr_schedule:
  warmup_epochs: 20
  warmup_start_lr: 0.005
  base_lr: 0.1
  step1_epoch: 150       # lr drops from 0.1 → 0.01 here
  step2_epoch: 200       # lr drops from 0.01 → 0.001 here
  final_lr: 0.001

loss:
  type: "cross_entropy"
  label_smoothing: 0.1   # small smoothing helps generalization on small datasets

weights:
  pretrained: null       # path to pre-trained weights (set after Stage 1)
  freeze_backbone: false # true for early fine-tuning steps
```

Create `HFA-SLR-GCN/Code/config/wlasl_pretrain.yaml`:

```yaml
# HFA-SLR-GCN/Code/config/wlasl_pretrain.yaml
# Stage 1: Pre-training on WLASL before fine-tuning on FSL-105

experiment:
  name: "hfa_gcn_wlasl_pretrain"
  output_dir: "output/wlasl_pretrain"
  log_dir: "logs/wlasl_pretrain"
  seed: 42

data:
  base_dir: "DATASET/WLASL-processed"    # must extract landmarks from WLASL too
  crop_len: 100
  num_classes: 300                        # use WLASL-300 for manageable pre-training

model:
  num_classes: 300
  drop_prob: 0.3         # less aggressive dropout on large dataset
  fusion: "adaptive"

training:
  phase: "train"
  batch_size: 64
  num_workers: 4
  max_epochs: 200        # shorter pre-training
  early_stop_patience: 30

optimizer:
  type: "SGD"
  weight_decay: 0.0001
  momentum: 0.9
  nesterov: true

lr_schedule:
  warmup_epochs: 10
  warmup_start_lr: 0.005
  base_lr: 0.1
  step1_epoch: 100
  step2_epoch: 150
  final_lr: 0.001

loss:
  type: "cross_entropy"
  label_smoothing: 0.05

weights:
  pretrained: null
  freeze_backbone: false
```

Create `HFA-SLR-GCN/Code/config/fsl105_finetune.yaml`:

```yaml
# HFA-SLR-GCN/Code/config/fsl105_finetune.yaml
# Stage 2: Fine-tuning the WLASL pre-trained model on FSL-105

experiment:
  name: "hfa_gcn_fsl105_finetune"
  output_dir: "output/fsl105_finetune"
  log_dir: "logs/fsl105_finetune"
  seed: 42

data:
  base_dir: "DATASET/FSL-105-processed"
  crop_len: 100
  num_classes: 105

model:
  num_classes: 105
  drop_prob: 0.5
  fusion: "adaptive"

training:
  phase: "train"
  batch_size: 32         # smaller batch during fine-tune
  num_workers: 4
  max_epochs: 300
  early_stop_patience: 50

optimizer:
  type: "SGD"
  weight_decay: 0.0001
  momentum: 0.9
  nesterov: true

lr_schedule:
  warmup_epochs: 5
  warmup_start_lr: 0.001
  base_lr: 0.01          # lower base LR for fine-tuning
  step1_epoch: 100
  step2_epoch: 200
  final_lr: 0.0001

loss:
  type: "cross_entropy"
  label_smoothing: 0.1

weights:
  pretrained: "output/wlasl_pretrain/best.pt"
  freeze_backbone: false  # fine-tune all layers
```

Create `HFA-SLR-GCN/Code/config/fsl105_test.yaml`:

```yaml
# HFA-SLR-GCN/Code/config/fsl105_test.yaml
# Evaluation config

experiment:
  name: "hfa_gcn_fsl105_test"
  output_dir: "output/fsl105_test"
  log_dir: "logs/fsl105_test"

data:
  base_dir: "DATASET/FSL-105-processed"
  crop_len: 100
  num_classes: 105

model:
  num_classes: 105
  drop_prob: 0.0         # no drop during evaluation
  fusion: "adaptive"

training:
  phase: "test"
  batch_size: 64
  num_workers: 4

weights:
  pretrained: "output/fsl105_finetune/best.pt"
```

---

## Step 8.3 — Verify Feeder

```bash
python HFA-SLR-GCN/Code/feeders/feeder.py
```

Expected output:
```
[Feeder] Loaded XXXX samples from DATASET/FSL-105-processed/joint/train
Joint: torch.Size([3, 100, 49])
Bone:  torch.Size([3, 100, 49])
Face:  torch.Size([3, 100, 20])
Label: 42
```

---

## Checklist Before Moving to Guide 09

- [ ] `feeder.py` loads data without errors
- [ ] Output shapes are `(3, 100, 49)`, `(3, 100, 49)`, `(3, 100, 20)`, `int`
- [ ] All 4 YAML config files created
- [ ] `fsl105_finetune.yaml` correctly points to WLASL pre-trained weights path

➡️ **Next: [09_transfer_learning.md](09_transfer_learning.md)**
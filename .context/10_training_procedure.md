# 10 — Training Procedure & `main.py`

> **Copilot Task:** Write `utils/metrics.py`, finalize `main.py`, and document the exact commands for all training stages.

---

## Step 10.1 — Write `utils/metrics.py`

Create `HFA-SLR-GCN/Code/utils/metrics.py`:

```python
# HFA-SLR-GCN/Code/utils/metrics.py
"""
Evaluation metrics for FSL sign language recognition.
"""

import torch
import numpy as np
from sklearn.metrics import f1_score, confusion_matrix


def top_k_accuracy(logits: torch.Tensor, labels: torch.Tensor, k: int = 1) -> float:
    """
    Computes Top-k accuracy.

    Args:
        logits: (N, num_classes) — raw model output scores
        labels: (N,) — ground truth class indices
        k:      number of top predictions to consider correct

    Returns:
        accuracy as float in [0, 1]
    """
    with torch.no_grad():
        top_k_preds = logits.topk(k, dim=1).indices   # (N, k)
        labels_expanded = labels.unsqueeze(1).expand_as(top_k_preds)  # (N, k)
        correct = top_k_preds.eq(labels_expanded).any(dim=1).sum().item()
        return correct / labels.size(0)


def compute_f1(logits: torch.Tensor, labels: torch.Tensor,
               average: str = "macro") -> float:
    """
    Computes macro/micro F1 score.

    Args:
        logits:  (N, num_classes)
        labels:  (N,)
        average: "macro" (unweighted mean per class) or "weighted"
    """
    preds = logits.argmax(dim=1).numpy()
    labels_np = labels.numpy()
    return f1_score(labels_np, preds, average=average, zero_division=0)


def compute_confusion_matrix(logits: torch.Tensor, labels: torch.Tensor,
                             num_classes: int = 105) -> np.ndarray:
    """Returns confusion matrix of shape (num_classes, num_classes)."""
    preds = logits.argmax(dim=1).numpy()
    labels_np = labels.numpy()
    return confusion_matrix(labels_np, preds, labels=list(range(num_classes)))


def per_class_accuracy(logits: torch.Tensor, labels: torch.Tensor,
                       num_classes: int = 105) -> dict:
    """
    Returns per-class accuracy dict: {class_idx: accuracy}
    """
    preds = logits.argmax(dim=1)
    acc = {}
    for c in range(num_classes):
        mask = labels == c
        if mask.sum() == 0:
            acc[c] = None
        else:
            acc[c] = (preds[mask] == c).float().mean().item()
    return acc


def print_metrics_summary(logits: torch.Tensor, labels: torch.Tensor,
                          num_classes: int = 105):
    """Prints a formatted metrics summary to console."""
    top1 = top_k_accuracy(logits, labels, k=1)
    top3 = top_k_accuracy(logits, labels, k=3)
    f1   = compute_f1(logits, labels, average="macro")
    f1w  = compute_f1(logits, labels, average="weighted")

    print("\n" + "="*50)
    print("  EVALUATION RESULTS")
    print("="*50)
    print(f"  Top-1 Accuracy:       {top1*100:.2f}%")
    print(f"  Top-3 Accuracy:       {top3*100:.2f}%")
    print(f"  Macro F1:             {f1:.4f}")
    print(f"  Weighted F1:          {f1w:.4f}")

    # Per-class summary: show 10 worst classes
    per_cls = per_class_accuracy(logits, labels, num_classes)
    valid = {k: v for k, v in per_cls.items() if v is not None}
    worst = sorted(valid.items(), key=lambda x: x[1])[:10]
    print("\n  10 Most Confused Classes:")
    for cls_idx, cls_acc in worst:
        print(f"    Class {cls_idx:3d}: {cls_acc*100:.1f}%")
    print("="*50 + "\n")
```

---

## Step 10.2 — Update `main.py`

Replace the content of `main.py` in the project root:

```python
# main.py  (project root)
"""
Entry point for HFA-SLR-GCN training and evaluation.

Usage:
  # Stage 1: Pre-train on WLASL
  python main.py --config HFA-SLR-GCN/Code/config/wlasl_pretrain.yaml

  # Stage 2: Fine-tune on FSL-105
  python main.py --config HFA-SLR-GCN/Code/config/fsl105_finetune.yaml

  # Evaluate on test set
  python main.py --config HFA-SLR-GCN/Code/config/fsl105_test.yaml

  # Override config values from command line:
  python main.py --config HFA-SLR-GCN/Code/config/fsl105_finetune.yaml \
                 --weights output/wlasl_pretrain/best.pt \
                 --batch_size 32
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "HFA-SLR-GCN", "Code"))

from processor.processor import Processor


def parse_args():
    parser = argparse.ArgumentParser(description="HFA-SLR-GCN Training")

    parser.add_argument("--config", required=True,
                        help="Path to YAML config file")
    parser.add_argument("--weights", default=None,
                        help="Override config pretrained weights path")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Override config batch size")
    parser.add_argument("--phase", default=None,
                        choices=["train", "test"],
                        help="Override config phase")
    parser.add_argument("--device", default=None,
                        help="Override device (cuda/cpu)")

    return parser.parse_args()


def main():
    args = parse_args()

    # Initialize processor from config
    processor = Processor(config_path=args.config)

    # Apply command-line overrides
    if args.weights:
        processor.cfg["weights"]["pretrained"] = args.weights
    if args.batch_size:
        processor.cfg["training"]["batch_size"] = args.batch_size
    if args.phase:
        processor.cfg["training"]["phase"] = args.phase

    # Run training or evaluation
    processor.run()


if __name__ == "__main__":
    main()
```

---

## Step 10.3 — Full Training Commands

### A. Stage 1 — Pre-train on WLASL

> **Prerequisites:** You must also extract landmarks from WLASL videos. Run `extract_landmarks.py` and `build_streams.py` on `DATASET/WLASL/` first, pointing `output_dir` to `DATASET/WLASL-processed/`.

```bash
python main.py --config HFA-SLR-GCN/Code/config/wlasl_pretrain.yaml
```

Monitor with TensorBoard:
```bash
tensorboard --logdir logs/wlasl_pretrain --port 6006
# Open http://localhost:6006 in browser
```

### B. Stage 2 — Fine-tune on FSL-105

```bash
python main.py --config HFA-SLR-GCN/Code/config/fsl105_finetune.yaml \
               --weights output/wlasl_pretrain/best.pt
```

### C. Baseline HA-GCN (for comparison)

Train the ORIGINAL HA-GCN from the cloned repo on FSL-105 (without facial stream):

```bash
# See HA-SLR-GCN/README.md for the baseline commands
# Ensure you use the same FSL-105 data splits for fair comparison
```

### D. Test / Evaluation Only

```bash
python main.py --config HFA-SLR-GCN/Code/config/fsl105_test.yaml \
               --weights output/fsl105_finetune/best.pt \
               --phase test
```

---

## Step 10.4 — Expected Training Output Format

```
Epoch 1/500 | Train loss: 4.6521 acc: 0.012 | Val Top-1: 0.0381 | Best: 0.0381 | No improve: 0/50
Epoch 2/500 | Train loss: 4.4123 acc: 0.031 | Val Top-1: 0.0571 | Best: 0.0571 | No improve: 0/50
...
💾 New best model saved (val acc: 0.8234)
...
⏹️  Early stopping at epoch 287.

✅ Training complete. Best val Top-1: 0.8891

Running final test evaluation...
==================================================
  EVALUATION RESULTS
==================================================
  Top-1 Accuracy:       XX.XX%
  Top-3 Accuracy:       XX.XX%
  Macro F1:             X.XXXX
  Weighted F1:          X.XXXX
  ...
```

---

## Step 10.5 — Troubleshooting

| Problem | Fix |
|---|---|
| `CUDA out of memory` | Reduce `batch_size` to 32 or 16 |
| `Loss is NaN` | Check that LR warm-up starts at 0.005 (not 0); check for zero-division in normalization |
| `Val acc stuck at ~1/105 = 0.95%` | Check label map — labels might all be 0 |
| `Training extremely slow` | Reduce `num_workers` to 2 or 0 on Windows |
| `MediaPipe landmarks all zeros` | Video resolution too low; check with `cap.read()` frame size > 320×240 |

---

## Checklist Before Moving to Guide 11

- [ ] `metrics.py` exists and `top_k_accuracy()` works
- [ ] `main.py` updated with argument parsing
- [ ] Stage 1 (WLASL) training has been started or is running
- [ ] TensorBoard is accessible and showing training curves

➡️ **Next: [11_evaluation.md](11_evaluation.md)**
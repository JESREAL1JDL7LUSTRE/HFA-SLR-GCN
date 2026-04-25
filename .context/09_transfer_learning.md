# 09 — Transfer Learning Strategy

> **Copilot Task:** Implement the two-stage transfer learning utility functions and write the weight loading/freezing logic in `processor.py`.

---

## Two-Stage Strategy Recap

```
Stage 1: Pre-train on WLASL (300 classes, ~2000 videos)
         ↓
         Save: output/wlasl_pretrain/best.pt
         ↓
Stage 2: Replace classifier head (300 → 105 classes)
         Load pre-trained backbone weights
         Fine-tune ALL layers on FSL-105
         ↓
         Save: output/fsl105_finetune/best.pt
```

---

## Step 9.1 — Write `processor.py`

Create `HFA-SLR-GCN/Code/processor/processor.py`:

```python
# HFA-SLR-GCN/Code/processor/processor.py
"""
Training and evaluation processor for HFA-SLR-GCN.
Handles:
  - Weight loading with class-head replacement for transfer learning
  - Training loop with warm-up LR schedule
  - Validation loop
  - Early stopping
  - Checkpoint saving
"""

import os
import time
import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from pathlib import Path

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from model.hfa_gcn import build_model
from feeders.feeder import build_dataloaders
from utils.metrics import top_k_accuracy, compute_f1


# ─── Weight Loading ───────────────────────────────────────────────────────────

def load_pretrained_weights(
    model: nn.Module,
    weight_path: str,
    target_num_classes: int,
    strict: bool = False,
) -> nn.Module:
    """
    Loads pre-trained weights into model, skipping classifier heads
    when the number of classes differs (Stage 1 → Stage 2).

    Args:
        model:               the new model with target_num_classes
        weight_path:         path to .pt checkpoint from Stage 1
        target_num_classes:  number of classes in the new task (105 for FSL)
        strict:              if False, ignore mismatched layers (classifier head)
    """
    if not os.path.exists(weight_path):
        raise FileNotFoundError(f"Pretrained weights not found: {weight_path}")

    checkpoint = torch.load(weight_path, map_location="cpu")
    state_dict = checkpoint.get("model_state_dict", checkpoint)

    # Filter out classifier heads (they have different output sizes)
    model_state = model.state_dict()
    filtered = {}
    skipped = []

    for k, v in state_dict.items():
        if k in model_state:
            if model_state[k].shape == v.shape:
                filtered[k] = v
            else:
                skipped.append(f"  Shape mismatch: {k} — {v.shape} vs {model_state[k].shape}")
        else:
            skipped.append(f"  Not in model: {k}")

    model.load_state_dict(filtered, strict=False)

    print(f"\n✅ Loaded {len(filtered)}/{len(state_dict)} weight tensors from {weight_path}")
    if skipped:
        print(f"⚠️  Skipped {len(skipped)} tensors (classifier head replacement expected):")
        for s in skipped[:5]:
            print(s)
        if len(skipped) > 5:
            print(f"  ... and {len(skipped)-5} more")

    return model


def freeze_backbone(model: nn.Module, unfreeze_fc: bool = True):
    """
    Freezes all parameters except the final FC classifiers.
    Useful for warm-starting the new classifier head before full fine-tuning.
    """
    for name, param in model.named_parameters():
        if "fc_joint" in name or "fc_bone" in name or "fc_face" in name \
                or "fusion_fc" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Frozen backbone: {trainable}/{total} params trainable")


def unfreeze_all(model: nn.Module):
    for param in model.parameters():
        param.requires_grad = True
    print("All layers unfrozen for full fine-tuning.")


# ─── LR Schedule ──────────────────────────────────────────────────────────────

def get_lr(epoch: int, cfg: dict) -> float:
    """
    Warm-up LR schedule from Song et al. (2025):
      Epochs 0–warmup:        linearly increase from warmup_start_lr to base_lr
      Epochs warmup–step1:    constant base_lr
      Epochs step1–step2:     constant 0.01
      Epochs step2–end:       constant final_lr
    """
    sch = cfg["lr_schedule"]
    wu = sch["warmup_epochs"]
    s1 = sch["step1_epoch"]
    s2 = sch["step2_epoch"]
    lr_start = sch["warmup_start_lr"]
    lr_base  = sch["base_lr"]
    lr_s1    = lr_base * 0.1     # = 0.01 when base is 0.1
    lr_final = sch["final_lr"]

    if epoch < wu:
        # Linear warm-up
        return lr_start + (lr_base - lr_start) * (epoch / max(wu, 1))
    elif epoch < s1:
        return lr_base
    elif epoch < s2:
        return lr_s1
    else:
        return lr_final


# ─── Training Loop ────────────────────────────────────────────────────────────

class Processor:
    def __init__(self, config_path: str):
        with open(config_path) as f:
            self.cfg = yaml.safe_load(f)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # Seed
        seed = self.cfg["experiment"].get("seed", 42)
        torch.manual_seed(seed)
        np.random.seed(seed)

        # Output dirs
        self.out_dir = Path(self.cfg["experiment"]["output_dir"])
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(self.cfg["experiment"]["log_dir"])

        # Build model
        model_cfg = self.cfg["model"]
        self.model = build_model(
            num_classes=model_cfg["num_classes"],
            drop_prob=model_cfg["drop_prob"],
            fusion=model_cfg["fusion"],
        ).to(self.device)

        # Load pretrained weights if specified
        wt_cfg = self.cfg.get("weights", {})
        if wt_cfg.get("pretrained"):
            self.model = load_pretrained_weights(
                self.model,
                wt_cfg["pretrained"],
                target_num_classes=model_cfg["num_classes"],
            )
        if wt_cfg.get("freeze_backbone", False):
            freeze_backbone(self.model)

        # Data
        self.train_loader, self.val_loader, self.test_loader = build_dataloaders(self.cfg)

        # Loss
        loss_cfg = self.cfg.get("loss", {})
        self.criterion = nn.CrossEntropyLoss(
            label_smoothing=loss_cfg.get("label_smoothing", 0.0)
        )

        # Optimizer
        opt_cfg = self.cfg["optimizer"]
        self.optimizer = optim.SGD(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=self.cfg["lr_schedule"]["base_lr"],
            weight_decay=opt_cfg["weight_decay"],
            momentum=opt_cfg["momentum"],
            nesterov=opt_cfg.get("nesterov", True),
        )

        self.best_val_acc = 0.0
        self.no_improve_epochs = 0

    def train_epoch(self, epoch: int):
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        # Set LR
        lr = get_lr(epoch, self.cfg)
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1} Train")
        for joint, bone, face, labels in pbar:
            joint  = joint.to(self.device)
            bone   = bone.to(self.device)
            face   = face.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()

            out, s_j, s_b, s_f = self.model(joint, bone, face)

            # Main loss + auxiliary losses on individual streams
            loss = self.criterion(out, labels)
            loss += 0.3 * self.criterion(s_j, labels)
            loss += 0.3 * self.criterion(s_b, labels)
            loss += 0.3 * self.criterion(s_f, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item() * labels.size(0)
            _, predicted = out.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

            pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct/total:.3f}")

        avg_loss = total_loss / total
        acc = correct / total
        self.writer.add_scalar("Loss/train", avg_loss, epoch)
        self.writer.add_scalar("Acc/train", acc, epoch)
        self.writer.add_scalar("LR", lr, epoch)
        return avg_loss, acc

    @torch.no_grad()
    def evaluate(self, loader, split="val"):
        self.model.eval()
        all_preds = []
        all_labels = []

        for joint, bone, face, labels in tqdm(loader, desc=f"Evaluating {split}"):
            joint  = joint.to(self.device)
            bone   = bone.to(self.device)
            face   = face.to(self.device)
            labels = labels.to(self.device)

            out, *_ = self.model(joint, bone, face)
            all_preds.append(out.cpu())
            all_labels.append(labels.cpu())

        preds = torch.cat(all_preds)
        labels = torch.cat(all_labels)

        top1 = top_k_accuracy(preds, labels, k=1)
        top3 = top_k_accuracy(preds, labels, k=3)
        f1   = compute_f1(preds, labels)

        print(f"  [{split}] Top-1: {top1:.4f} | Top-3: {top3:.4f} | F1: {f1:.4f}")
        return top1, top3, f1

    def save_checkpoint(self, epoch: int, val_acc: float, is_best: bool):
        ckpt = {
            "epoch": epoch,
            "val_acc": val_acc,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": self.cfg,
        }
        torch.save(ckpt, str(self.out_dir / "last.pt"))
        if is_best:
            torch.save(ckpt, str(self.out_dir / "best.pt"))
            print(f"  💾 New best model saved (val acc: {val_acc:.4f})")

    def run(self):
        phase = self.cfg["training"]["phase"]

        if phase == "test":
            print("Running in TEST mode.")
            self.evaluate(self.test_loader, split="test")
            return

        max_epochs = self.cfg["training"]["max_epochs"]
        patience   = self.cfg["training"]["early_stop_patience"]

        for epoch in range(max_epochs):
            train_loss, train_acc = self.train_epoch(epoch)
            val_top1, val_top3, val_f1 = self.evaluate(self.val_loader, split="val")

            self.writer.add_scalar("Acc/val_top1", val_top1, epoch)
            self.writer.add_scalar("Acc/val_top3", val_top3, epoch)
            self.writer.add_scalar("F1/val", val_f1, epoch)

            is_best = val_top1 > self.best_val_acc
            if is_best:
                self.best_val_acc = val_top1
                self.no_improve_epochs = 0
            else:
                self.no_improve_epochs += 1

            self.save_checkpoint(epoch, val_top1, is_best)

            print(f"Epoch {epoch+1}/{max_epochs} | "
                  f"Train loss: {train_loss:.4f} acc: {train_acc:.3f} | "
                  f"Val Top-1: {val_top1:.4f} | "
                  f"Best: {self.best_val_acc:.4f} | "
                  f"No improve: {self.no_improve_epochs}/{patience}")

            if self.no_improve_epochs >= patience:
                print(f"\n⏹️  Early stopping at epoch {epoch+1}.")
                break

        print(f"\n✅ Training complete. Best val Top-1: {self.best_val_acc:.4f}")
        self.writer.close()

        # Final test evaluation
        print("\nRunning final test evaluation...")
        best_ckpt = torch.load(str(self.out_dir / "best.pt"), map_location=self.device)
        self.model.load_state_dict(best_ckpt["model_state_dict"])
        self.evaluate(self.test_loader, split="test")
```

---

## Checklist Before Moving to Guide 10

- [ ] `processor.py` imports cleanly
- [ ] `load_pretrained_weights()` handles shape mismatches gracefully
- [ ] `get_lr()` returns correct values for epochs 0, 25, 160, 210
- [ ] `Processor("path/to/config.yaml")` initializes without error (even without data)

➡️ **Next: [10_training_procedure.md](10_training_procedure.md)**
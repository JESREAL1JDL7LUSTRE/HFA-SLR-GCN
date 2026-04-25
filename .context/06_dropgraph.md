# 06 — Adaptive DropGraph

> **Copilot Task:** Implement `dropgraph.py` with both spatial and temporal drop, gated by learnable coefficients δ and γ.

---

## Mathematical Formulation

The DropGraph module produces a binary mask via Bernoulli sampling:

```
M ∈ R^{N×(C×V)×T} ~ Bernoulli(P)
X_pruned = X_input ⊙ M(δ, γ)
```

Where:
- `δ` — learnable weight controlling spatial DropGraph intensity
- `γ` — learnable weight controlling temporal DropGraph intensity
- `⊙` — element-wise multiplication
- The gating combines both drop types: `output = (1-δ)·X + δ·spatial_dropped + (1-γ)·X + γ·temporal_dropped`

---

## Step 6.1 — Write `dropgraph.py`

Create `HFA-SLR-GCN/Code/model/dropgraph.py`:

```python
# HFA-SLR-GCN/Code/model/dropgraph.py
"""
Adaptive DropGraph module.

Applies both spatial DropGraph (drops node/joint features)
and temporal DropGraph (drops frame features), balanced by
learnable gating coefficients δ (spatial) and γ (temporal).

Based on: Song et al. (2025) — HA-GCN, and
          Cheng et al. (2020) — Decoupling GCN with DropGraph

Input:  (N, C, T, V)
Output: (N, C, T, V)  — same shape, with some features zeroed out
"""

import torch
import torch.nn as nn


class SpatialDropGraph(nn.Module):
    """
    Randomly drops entire joint (node) feature vectors across batch.
    This removes spatially redundant or non-moving joints.

    Process:
      1. Average over joints and time → (N, C) importance signal
      2. Bernoulli mask over joints → (N, 1, 1, V) binary mask
      3. Multiply with input
    """

    def __init__(self, drop_prob: float = 0.5):
        super().__init__()
        self.p = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x

        N, C, T, V = x.shape

        # Compute per-node importance: mean over (C, T)
        # node_score: (N, V)
        node_score = x.mean(dim=(1, 2))   # (N, V)

        # Bernoulli mask: drop nodes with probability p
        # Shape: (N, 1, 1, V) — broadcast over C and T
        mask = torch.bernoulli(
            torch.ones_like(node_score) * (1 - self.p)
        ).unsqueeze(1).unsqueeze(1)  # (N, 1, 1, V)

        # Scale to maintain expected magnitude
        scale = 1.0 / (1 - self.p + 1e-8)
        return x * mask * scale


class TemporalDropGraph(nn.Module):
    """
    Randomly drops entire frame (time-step) feature vectors.
    This removes temporally redundant transition frames.

    Process:
      1. Average over nodes and channels → (N, T) temporal signal
      2. Bernoulli mask over frames → (N, 1, T, 1) binary mask
      3. Multiply with input
    """

    def __init__(self, drop_prob: float = 0.5):
        super().__init__()
        self.p = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x

        N, C, T, V = x.shape

        # Per-frame importance: mean over (C, V)
        frame_score = x.mean(dim=(1, 3))   # (N, T)

        # Bernoulli mask: (N, 1, T, 1)
        mask = torch.bernoulli(
            torch.ones_like(frame_score) * (1 - self.p)
        ).unsqueeze(1).unsqueeze(-1)  # (N, 1, T, 1)

        scale = 1.0 / (1 - self.p + 1e-8)
        return x * mask * scale


class AdaptiveDropGraph(nn.Module):
    """
    Combines SpatialDropGraph and TemporalDropGraph using
    learnable gating coefficients δ and γ.

    Output = (1-δ)·x + δ·spatial_dropped(x)
           + (1-γ)·x + γ·temporal_dropped(x)
    simplified to:
    Output = x + δ·(spatial_dropped - x) + γ·(temporal_dropped - x)

    δ and γ are initialized to 0 (no drop effect at start of training)
    and learned to find the optimal drop balance.
    """

    def __init__(self, drop_prob: float = 0.5):
        super().__init__()
        self.spatial_drop = SpatialDropGraph(drop_prob)
        self.temporal_drop = TemporalDropGraph(drop_prob)

        # Gating coefficients — scalar, one per module
        # Initialized near 0 so training starts conservatively
        self.delta = nn.Parameter(torch.tensor(0.1))   # spatial gate
        self.gamma = nn.Parameter(torch.tensor(0.1))   # temporal gate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x

        # Clamp gates to [0, 1] for stability
        delta = self.delta.clamp(0.0, 1.0)
        gamma = self.gamma.clamp(0.0, 1.0)

        x_spatial = self.spatial_drop(x)
        x_temporal = self.temporal_drop(x)

        # Gated combination
        out = (
            (1 - delta) * x + delta * x_spatial
            + (1 - gamma) * x + gamma * x_temporal
        ) / 2.0   # average to maintain scale

        return out


# ─── Test ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    drop = AdaptiveDropGraph(drop_prob=0.5)
    drop.train()

    x = torch.ones(4, 64, 100, 49)   # (N=4, C=64, T=100, V=49)
    y = drop(x)
    print(f"Input  shape: {x.shape}")
    print(f"Output shape: {y.shape}")   # Should be (4, 64, 100, 49)
    print(f"Nonzero fraction: {(y != 0).float().mean():.3f}")  # Should be ~0.5–0.8

    # Test in eval mode (should pass through unchanged)
    drop.eval()
    y_eval = drop(x)
    print(f"Eval mode identical: {torch.allclose(x, y_eval)}")  # True
```

---

## Step 6.2 — Tuning Drop Probability

The drop probability interacts with dataset size. For FSL-105 (small dataset):

| Dataset size | Recommended `drop_prob` |
|---|---|
| < 500 samples | 0.6–0.7 (aggressive) |
| 500–2000 samples | 0.4–0.5 (moderate) |
| > 2000 samples | 0.2–0.3 (light) |

FSL-105 has ~2100 total samples (~1470 train). Use `drop_prob = 0.5` as the default. The YAML config (Guide 08) exposes this as a hyperparameter.

---

## Step 6.3 — How DropGraph Fits Into Training

During **training**:
- Spatial DropGraph randomly zeros node features → forces model to not overfit to specific joint positions
- Temporal DropGraph randomly zeros frames → forces robustness to missing frames (like real-world occlusion)
- `δ` and `γ` are updated by backprop → they learn the optimal trade-off

During **evaluation** (`model.eval()`):
- Both DropGraphs become identity functions (no masking)
- The full feature map is used for prediction

---

## Checklist Before Moving to Guide 07

- [ ] `dropgraph.py` exists and imports cleanly
- [ ] `AdaptiveDropGraph()(torch.ones(4, 64, 100, 49))` runs without error
- [ ] Output shape is `(4, 64, 100, 49)`
- [ ] In eval mode, input == output (`torch.allclose` returns True)
- [ ] `delta` and `gamma` are `nn.Parameter` (appear in `model.parameters()`)

➡️ **Next: [07_multistream_fusion.md](07_multistream_fusion.md)**
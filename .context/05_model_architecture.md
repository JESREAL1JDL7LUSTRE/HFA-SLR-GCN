# 05 — Model Architecture

> **Copilot Task:** Implement the HFA-GCN layer, HA-GCN blocks, facial GCN layers, and the top-level `HFA_GCN` model class.

---

## Propagation Formula (Reference)

```
f_out = Σ_{k=1}^{Kv}  W_k · f_in · (A_k + B_k + α·SH_k + β·PH_k + λ·FG_k)
```

Where:
- `A_k` — fixed normalized body adjacency (registered as buffer)
- `B_k` — adaptive learned attention matrix (`nn.Parameter`)
- `SH_k` — fixed structured hand graph (registered as buffer)
- `PH_k` — parameterized hand graph (`nn.Parameter`)
- `FG_k` — facial graph (`nn.Parameter` for the FG stream)
- `α, β, λ` — per-layer scalar coefficients (`nn.Parameter`)

---

## Step 5.1 — Write `ha_gcn_layer.py` (Hand Stream GCN Layer)

Create `HFA-SLR-GCN/Code/model/ha_gcn_layer.py`:

```python
# HFA-SLR-GCN/Code/model/ha_gcn_layer.py
"""
Hand-Aware Graph Convolution Layer.
Implements: f_out = Σ_k W_k · f_in · (A_k + B_k + α·SH_k + β·PH_k)

Input:  (N, C_in,  T, V)   where V = 49 (hand+body nodes)
Output: (N, C_out, T, V)
"""

import torch
import torch.nn as nn
import numpy as np
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from graph.hand_graph import HandGraph


class HAGCNLayer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n_nodes: int = 49,
        Kv: int = 3,           # spatial kernel partitions
        hand_graph: HandGraph = None,
    ):
        super().__init__()
        self.Kv = Kv
        self.n = n_nodes

        # Graph initialization
        if hand_graph is None:
            hand_graph = HandGraph(n_nodes)

        A = torch.tensor(hand_graph.A, dtype=torch.float32)    # (N, N)
        SH = torch.tensor(hand_graph.SH, dtype=torch.float32)  # (N, N)

        # Fixed graphs — not updated by optimizer
        self.register_buffer("A", A.unsqueeze(0).repeat(Kv, 1, 1))    # (Kv, N, N)
        self.register_buffer("SH", SH.unsqueeze(0).repeat(Kv, 1, 1))  # (Kv, N, N)

        # Learnable adaptive graph B_k
        self.B = nn.Parameter(
            torch.zeros(Kv, n_nodes, n_nodes, dtype=torch.float32)
        )
        nn.init.xavier_uniform_(self.B.view(Kv, -1).unsqueeze(0)).squeeze(0)

        # Learnable parameterized hand graph PH_k
        self.PH = nn.Parameter(
            torch.zeros(Kv, n_nodes, n_nodes, dtype=torch.float32)
        )
        nn.init.xavier_uniform_(self.PH.view(Kv, -1).unsqueeze(0)).squeeze(0)

        # Scalar gating coefficients (α for SH, β for PH)
        self.alpha = nn.Parameter(torch.zeros(Kv, 1, 1))  # SH coefficient
        self.beta = nn.Parameter(torch.zeros(Kv, 1, 1))   # PH coefficient

        # Convolution weights: one per partition
        self.W = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            for _ in range(Kv)
        ])

        # Residual connection
        if in_channels != out_channels:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.residual = nn.Identity()

        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, C_in, T, V)
        Returns:
            out: (N, C_out, T, V)
        """
        N, C, T, V = x.shape
        res = self.residual(x)
        out = torch.zeros(N, self.W[0].out_channels, T, V, device=x.device, dtype=x.dtype)

        for k in range(self.Kv):
            # Combined adjacency: A + B + α·SH + β·PH
            adj = (
                self.A[k]
                + self.B[k]
                + self.alpha[k] * self.SH[k]
                + self.beta[k] * self.PH[k]
            )  # (V, V)

            # Graph convolution: x @ adj → (N, C, T, V)
            # Efficient: reshape x to (N*C, T, V) then matmul
            x_reshaped = x.permute(0, 2, 1, 3).contiguous().view(N * T, C, V)
            x_conv = torch.matmul(x_reshaped, adj)       # (N*T, C, V)
            x_conv = x_conv.view(N, T, C, V).permute(0, 2, 1, 3)  # (N, C, T, V)

            # Channel mixing: 1×1 conv
            out = out + self.W[k](x_conv)

        out = self.bn(out)
        return torch.relu(out + res)
```

---

## Step 5.2 — Write `facial_gcn_layer.py` (Facial NMS GCN Layer)

Create `HFA-SLR-GCN/Code/model/facial_gcn_layer.py`:

```python
# HFA-SLR-GCN/Code/model/facial_gcn_layer.py
"""
Facial Graph Convolution Layer.
Operates on 20 facial NMS nodes.
Implements: f_out = Σ_k W_k · f_in · (A_face_k + FG_k · λ)
"""

import torch
import torch.nn as nn
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from graph.facial_graph import FacialGraph


class FacialGCNLayer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n_face_nodes: int = 20,
        Kv: int = 3,
        facial_graph: FacialGraph = None,
    ):
        super().__init__()
        self.Kv = Kv
        self.n = n_face_nodes

        if facial_graph is None:
            facial_graph = FacialGraph(n_face_nodes)

        A_face = torch.tensor(facial_graph.A_face, dtype=torch.float32)
        self.register_buffer("A_face", A_face.unsqueeze(0).repeat(Kv, 1, 1))

        # Learnable facial graph FG_k — captures dynamic facial dependencies
        self.FG = nn.Parameter(
            torch.zeros(Kv, n_face_nodes, n_face_nodes, dtype=torch.float32)
        )
        nn.init.xavier_uniform_(self.FG.view(Kv, -1).unsqueeze(0)).squeeze(0)

        # Lambda coefficient for FG
        self.lam = nn.Parameter(torch.zeros(Kv, 1, 1))

        self.W = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            for _ in range(Kv)
        ])

        if in_channels != out_channels:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.residual = nn.Identity()

        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, C_in, T, V_face)  where V_face = 20
        Returns:
            out: (N, C_out, T, V_face)
        """
        N, C, T, V = x.shape
        res = self.residual(x)
        out = torch.zeros(N, self.W[0].out_channels, T, V, device=x.device, dtype=x.dtype)

        for k in range(self.Kv):
            adj = self.A_face[k] + self.lam[k] * self.FG[k]
            x_reshaped = x.permute(0, 2, 1, 3).contiguous().view(N * T, C, V)
            x_conv = torch.matmul(x_reshaped, adj).view(N, T, C, V).permute(0, 2, 1, 3)
            out = out + self.W[k](x_conv)

        return torch.relu(self.bn(out) + res)
```

---

## Step 5.3 — Write `hfa_gcn.py` (Full Model)

Create `HFA-SLR-GCN/Code/model/hfa_gcn.py`:

```python
# HFA-SLR-GCN/Code/model/hfa_gcn.py
"""
HFA-SLR-GCN: Multimodal Hand-and-Face-Aware GCN for FSL Recognition.

Architecture:
  - Hand stream (joint or bone): 10 HA-GC blocks over 49 nodes
  - Facial NMS stream:           10 Facial GC blocks over 20 nodes
  - Adaptive DropGraph in each block
  - Feature-level adaptive fusion
  - Softmax classifier
"""

import torch
import torch.nn as nn
from .ha_gcn_layer import HAGCNLayer
from .facial_gcn_layer import FacialGCNLayer
from .dropgraph import AdaptiveDropGraph


# Channel schedule per block (following original HA-GCN)
CHANNEL_SCHEDULE = [64, 64, 64, 64, 128, 128, 128, 256, 256, 256]
N_BLOCKS = 10

N_HAND_BODY = 49
N_FACE = 20


class HaGcnBlock(nn.Module):
    """Single HA-GC block: GCN layer → BN → ReLU → DropGraph → TC → BN → ReLU"""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1,
                 n_nodes: int = N_HAND_BODY, drop_prob: float = 0.5,
                 is_facial: bool = False):
        super().__init__()
        self.is_facial = is_facial

        if is_facial:
            self.gcn = FacialGCNLayer(in_ch, out_ch, n_face_nodes=n_nodes)
        else:
            self.gcn = HAGCNLayer(in_ch, out_ch, n_nodes=n_nodes)

        self.drop = AdaptiveDropGraph(drop_prob=drop_prob)

        # Temporal convolution
        self.tc = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=(9, 1),
                      stride=(stride, 1), padding=(4, 0)),
            nn.BatchNorm2d(out_ch),
        )

        self.relu = nn.ReLU(inplace=True)

        # Residual
        if in_ch != out_ch or stride != 1:
            self.res = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.res = nn.Identity()

    def forward(self, x):
        res = self.res(x)
        x = self.gcn(x)
        x = self.drop(x)
        x = self.tc(x)
        return self.relu(x + res)


class HandStream(nn.Module):
    """10-block HA-GCN processing hand+body nodes."""

    def __init__(self, in_channels: int = 3, n_nodes: int = N_HAND_BODY,
                 drop_prob: float = 0.5):
        super().__init__()
        self.bn_input = nn.BatchNorm1d(in_channels * n_nodes)
        channels = [in_channels] + CHANNEL_SCHEDULE

        self.blocks = nn.ModuleList()
        for i in range(N_BLOCKS):
            stride = 2 if i == 4 else 1   # downsample temporal at block 5
            self.blocks.append(
                HaGcnBlock(channels[i], channels[i + 1],
                           stride=stride, n_nodes=n_nodes,
                           drop_prob=drop_prob, is_facial=False)
            )

    def forward(self, x):
        # x: (N, C, T, V)
        N, C, T, V = x.shape
        x = x.permute(0, 1, 3, 2).contiguous().view(N, C * V, T)
        x = self.bn_input(x)
        x = x.view(N, C, V, T).permute(0, 1, 3, 2)
        for blk in self.blocks:
            x = blk(x)
        return x   # (N, 256, T', V)


class FacialStream(nn.Module):
    """10-block Facial GCN processing 20 face NMS nodes."""

    def __init__(self, in_channels: int = 3, n_nodes: int = N_FACE,
                 drop_prob: float = 0.5):
        super().__init__()
        self.bn_input = nn.BatchNorm1d(in_channels * n_nodes)
        channels = [in_channels] + CHANNEL_SCHEDULE

        self.blocks = nn.ModuleList()
        for i in range(N_BLOCKS):
            stride = 2 if i == 4 else 1
            self.blocks.append(
                HaGcnBlock(channels[i], channels[i + 1],
                           stride=stride, n_nodes=n_nodes,
                           drop_prob=drop_prob, is_facial=True)
            )

    def forward(self, x):
        N, C, T, V = x.shape
        x = x.permute(0, 1, 3, 2).contiguous().view(N, C * V, T)
        x = self.bn_input(x)
        x = x.view(N, C, V, T).permute(0, 1, 3, 2)
        for blk in self.blocks:
            x = blk(x)
        return x   # (N, 256, T', V_face)


class HFA_GCN(nn.Module):
    """
    Full HFA-SLR-GCN model.

    Input:
      joint_x:  (N, 3, T, 49)   — joint stream
      bone_x:   (N, 3, T, 49)   — bone stream
      face_x:   (N, 3, T, 20)   — facial NMS stream

    Output:
      logits:   (N, num_classes)
    """

    def __init__(
        self,
        num_classes: int = 105,
        drop_prob: float = 0.5,
        fusion: str = "adaptive",   # "max" | "avg" | "adaptive"
    ):
        super().__init__()
        self.fusion_type = fusion

        # Three parallel streams
        self.joint_stream = HandStream(in_channels=3, n_nodes=N_HAND_BODY, drop_prob=drop_prob)
        self.bone_stream = HandStream(in_channels=3, n_nodes=N_HAND_BODY, drop_prob=drop_prob)
        self.face_stream = FacialStream(in_channels=3, n_nodes=N_FACE, drop_prob=drop_prob)

        # Global average pool
        self.gap = nn.AdaptiveAvgPool2d(1)

        # Per-stream classifiers (needed for score-level fusion in training)
        feat_dim = 256
        self.fc_joint = nn.Linear(feat_dim, num_classes)
        self.fc_bone = nn.Linear(feat_dim, num_classes)
        self.fc_face = nn.Linear(feat_dim, num_classes)

        # Adaptive fusion layer (learns weights for each stream's scores)
        if fusion == "adaptive":
            self.fusion_fc = nn.Linear(num_classes * 3, num_classes)

    def forward_stream(self, stream_net, fc, x):
        feat = stream_net(x)             # (N, 256, T', V)
        feat = self.gap(feat)            # (N, 256, 1, 1)
        feat = feat.view(feat.size(0), -1)  # (N, 256)
        score = fc(feat)                 # (N, num_classes)
        return score

    def forward(self, joint_x, bone_x, face_x):
        s_joint = self.forward_stream(self.joint_stream, self.fc_joint, joint_x)
        s_bone = self.forward_stream(self.bone_stream, self.fc_bone, bone_x)
        s_face = self.forward_stream(self.face_stream, self.fc_face, face_x)

        if self.fusion_type == "max":
            out = torch.stack([s_joint, s_bone, s_face], dim=0).max(dim=0).values
        elif self.fusion_type == "avg":
            out = (s_joint + s_bone + s_face) / 3.0
        else:  # adaptive
            combined = torch.cat([s_joint, s_bone, s_face], dim=-1)  # (N, num_classes*3)
            out = self.fusion_fc(combined)

        return out, s_joint, s_bone, s_face  # also return per-stream for aux loss


# ─── Model Factory ────────────────────────────────────────────────────────────

def build_model(num_classes: int = 105, **kwargs) -> HFA_GCN:
    model = HFA_GCN(num_classes=num_classes, **kwargs)
    return model


# ─── Quick size check ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    from thop import profile

    model = build_model(num_classes=105)
    model.eval()

    joint = torch.randn(1, 3, 150, 49)
    bone  = torch.randn(1, 3, 150, 49)
    face  = torch.randn(1, 3, 150, 20)

    with torch.no_grad():
        out, *_ = model(joint, bone, face)
    print(f"Output shape: {out.shape}")   # (1, 105)

    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {params / 1e6:.2f}M")
    # Target: ~5–8M (original HA-GCN is 3.48M; facial stream adds ~2M)
```

---

## Step 5.4 — Verify Model Builds

```bash
cd HFA-SLR-GCN/Code/model
python hfa_gcn.py
```

Expected output:
```
Output shape: torch.Size([1, 105])
Trainable parameters: X.XXM
```

---

## Checklist Before Moving to Guide 06

- [ ] `ha_gcn_layer.py` imports and instantiates without error
- [ ] `facial_gcn_layer.py` imports and instantiates without error
- [ ] `hfa_gcn.py` — `build_model()` returns a model without error
- [ ] Forward pass `model(joint, bone, face)` produces `(1, 105)` output
- [ ] Parameter count printed (should be between 4M–10M)

➡️ **Next: [06_dropgraph.md](06_dropgraph.md)**
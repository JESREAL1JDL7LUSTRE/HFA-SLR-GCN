# 04 — Graph Construction

> **Copilot Task:** Write `hand_graph.py` and `facial_graph.py`. These define the adjacency matrices used in the GCN layers.

---

## Overview of Graphs in the Model

| Graph | Variable | Type | Description |
|-------|----------|------|-------------|
| Body + Attention | `A_k + B_k` | Fixed + Learned | Standard ST-GCN graph over 49 nodes |
| Structured Hand | `SH_k` | Fixed (0/1) | Physical finger joint connections |
| Parameterized Hand | `PH_k` | Learned (float) | Non-physical long-range dependencies |
| Facial Graph | `FG_k` | Fixed + Learned | Connections between 20 face NMS nodes |

---

## Step 4.1 — Write `hand_graph.py`

Create `HFA-SLR-GCN/Code/graph/hand_graph.py`:

```python
# HFA-SLR-GCN/Code/graph/hand_graph.py
"""
Defines the adjacency matrices for the hand stream.

N_HAND_BODY = 49 nodes:
  - 0–6:   upper body
  - 7–27:  left hand (21 keypoints)
  - 28–48: right hand (21 keypoints)

Note: Facial nodes (49–68) are NOT included in this graph.
The hand graph operates on the first 49 nodes.
"""

import numpy as np
import torch


N_HAND_BODY = 49

# ─── Physical Connections ─────────────────────────────────────────────────────

# Upper body edges
BODY_EDGES = [
    (0, 1), (0, 2),          # nose → shoulders
    (1, 3), (2, 4),          # shoulder → elbow
    (3, 5), (4, 6),          # elbow → wrist
]

# MediaPipe hand topology (0-indexed, local to each hand)
HAND_EDGES_LOCAL = [
    # Wrist to palm bases
    (0, 1), (0, 5), (0, 9), (0, 13), (0, 17),
    # Thumb
    (1, 2), (2, 3), (3, 4),
    # Index
    (5, 6), (6, 7), (7, 8),
    # Middle
    (9, 10), (10, 11), (11, 12),
    # Ring
    (13, 14), (14, 15), (15, 16),
    # Pinky
    (17, 18), (18, 19), (19, 20),
    # Palm connections
    (1, 5), (5, 9), (9, 13), (13, 17),
]

# Wrist connects to body wrist nodes
# Left wrist: body node 5 ↔ left hand wrist: node 7
# Right wrist: body node 6 ↔ right hand wrist: node 28
WRIST_CONNECTIONS = [
    (5, 7),   # body left wrist → hand left wrist
    (6, 28),  # body right wrist → hand right wrist
]


def _build_body_adjacency() -> np.ndarray:
    """Physical body adjacency matrix — N_HAND_BODY × N_HAND_BODY"""
    A = np.zeros((N_HAND_BODY, N_HAND_BODY), dtype=np.float32)
    for i, j in BODY_EDGES + WRIST_CONNECTIONS:
        A[i, j] = 1.0
        A[j, i] = 1.0
    # Self-connections
    np.fill_diagonal(A, 1.0)
    return A


def _normalize(A: np.ndarray) -> np.ndarray:
    """Symmetric normalization: D^{-1/2} A D^{-1/2}"""
    D = np.diag(A.sum(axis=1))
    D_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(D.diagonal(), 1e-8)))
    return D_inv_sqrt @ A @ D_inv_sqrt


class HandGraph:
    """
    Container for all hand-stream adjacency matrices.

    Usage:
        hg = HandGraph()
        A = hg.A            # normalized body adjacency (49×49) — fixed
        SH = hg.SH          # structured hand adjacency (49×49) — fixed
        # B_k and PH_k are learnable Parameters in the model, not here
    """

    def __init__(self, n_nodes: int = N_HAND_BODY):
        self.n = n_nodes

        # Physical body + wrist adjacency
        A_raw = _build_body_adjacency()
        self.A = _normalize(A_raw)           # (49, 49)

        # Structured Hand (SH) graph
        self.SH = self._build_sh()           # (49, 49)

    def _build_sh(self) -> np.ndarray:
        """
        SH graph: only the hand joints are connected.
        Body joints are excluded to isolate hand topology.
        """
        SH = np.zeros((self.n, self.n), dtype=np.float32)

        # Left hand (offset = 7)
        offset = 7
        for i, j in HAND_EDGES_LOCAL:
            SH[offset + i, offset + j] = 1.0
            SH[offset + j, offset + i] = 1.0

        # Right hand (offset = 28)
        offset = 28
        for i, j in HAND_EDGES_LOCAL:
            SH[offset + i, offset + j] = 1.0
            SH[offset + j, offset + i] = 1.0

        np.fill_diagonal(SH, 1.0)
        return _normalize(SH)

    def get_adjacency_tensor(self) -> torch.Tensor:
        """Returns A as a torch tensor for use in model initialization."""
        return torch.tensor(self.A, dtype=torch.float32)

    def get_sh_tensor(self) -> torch.Tensor:
        return torch.tensor(self.SH, dtype=torch.float32)
```

---

## Step 4.2 — Write `facial_graph.py`

Create `HFA-SLR-GCN/Code/graph/facial_graph.py`:

```python
# HFA-SLR-GCN/Code/graph/facial_graph.py
"""
Defines adjacency matrices for the Facial NMS Graph Stream.

N_FACE = 20 nodes (local indexing 0–19):

Node layout (corresponds to FACE_NMS_INDICES in extract_landmarks.py):
  0–7:   Mouth region (8 nodes)
  8–10:  Left eyebrow (3 nodes)
  11–13: Right eyebrow (3 nodes)
  14–15: Left eye corners (2 nodes)
  16–17: Right eye corners (2 nodes)
  18:    Nose tip
  19:    Chin

These nodes are stored at positions 49–68 in the full 69-node array.
"""

import numpy as np
import torch

N_FACE = 20

# Physical facial landmark connections
FACE_EDGES = [
    # Mouth ring (nodes 0–7)
    (0, 1),   # left corner → right corner
    (0, 2), (1, 2),   # corners → upper lip center
    (0, 3), (1, 3),   # corners → lower lip center
    (2, 4), (2, 5),   # upper lip center → sides
    (3, 6), (3, 7),   # lower lip center → sides
    (4, 6), (5, 7),   # lip sides connect

    # Left eyebrow (nodes 8–10)
    (8, 9), (9, 10), (8, 10),

    # Right eyebrow (nodes 11–13)
    (11, 12), (12, 13), (11, 13),

    # Left eye corners (nodes 14–15)
    (14, 15),

    # Right eye corners (nodes 16–17)
    (16, 17),

    # Inter-region connections (face geometry)
    (18, 0),   # nose → left mouth corner
    (18, 1),   # nose → right mouth corner
    (18, 8),   # nose → left brow inner
    (18, 11),  # nose → right brow inner
    (18, 14),  # nose → left eye inner
    (18, 16),  # nose → right eye inner
    (19, 0),   # chin → left mouth corner
    (19, 1),   # chin → right mouth corner
    (19, 18),  # chin → nose (vertical axis)

    # Brow to eye connections
    (8, 14),   # left brow inner → left eye inner
    (10, 15),  # left brow outer → left eye outer
    (11, 16),  # right brow inner → right eye inner
    (13, 17),  # right brow outer → right eye outer
]


def _normalize(A: np.ndarray) -> np.ndarray:
    D = np.diag(A.sum(axis=1))
    D_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(D.diagonal(), 1e-8)))
    return D_inv_sqrt @ A @ D_inv_sqrt


class FacialGraph:
    """
    Container for facial NMS adjacency matrices.

    Usage:
        fg = FacialGraph()
        A_face = fg.A_face      # normalized facial adjacency (20×20) — fixed
        # The learned FG_k is a nn.Parameter in the model
    """

    def __init__(self, n_nodes: int = N_FACE):
        self.n = n_nodes
        self.A_face = self._build_face_adj()   # (20, 20)

    def _build_face_adj(self) -> np.ndarray:
        A = np.zeros((self.n, self.n), dtype=np.float32)
        for i, j in FACE_EDGES:
            if i < self.n and j < self.n:
                A[i, j] = 1.0
                A[j, i] = 1.0
        np.fill_diagonal(A, 1.0)
        return _normalize(A)

    def get_adjacency_tensor(self) -> torch.Tensor:
        return torch.tensor(self.A_face, dtype=torch.float32)


# ─── Visualize graph (optional debug) ────────────────────────────────────────

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    hg = __import__("hand_graph", fromlist=["HandGraph"]).HandGraph()
    fg = FacialGraph()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(hg.A, cmap="Blues")
    axes[0].set_title("Body Adjacency A (49×49)")

    axes[1].imshow(hg.SH, cmap="Greens")
    axes[1].set_title("Structured Hand SH (49×49)")

    axes[2].imshow(fg.A_face, cmap="Oranges")
    axes[2].set_title("Facial Graph FG (20×20)")

    plt.tight_layout()
    plt.savefig("graph_visualization.png", dpi=150)
    print("Graph visualization saved to graph_visualization.png")
```

---

## Step 4.3 — Verify Graph Construction

```bash
cd HFA-SLR-GCN/Code/graph
python facial_graph.py
# Should save graph_visualization.png
```

Check visually:
- `A` (49×49): band-diagonal with wrist-to-hand connections visible
- `SH` (49×49): two distinct blocks (left/right hand), sparse
- `FG` (20×20): dense mouth region, sparser brow/eye clusters

---

## Checklist Before Moving to Guide 05

- [ ] `hand_graph.py` exists and `HandGraph()` instantiates without error
- [ ] `facial_graph.py` exists and `FacialGraph()` instantiates without error
- [ ] `hg.A.shape == (49, 49)` and `hg.SH.shape == (49, 49)`
- [ ] `fg.A_face.shape == (20, 20)`
- [ ] Graph visualization saved and looks sensible

➡️ **Next: [05_model_architecture.md](05_model_architecture.md)**
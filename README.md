# HFA-SLR-GCN Implementation Guide
## A Multimodal Hand-and-Face-Aware Graph Convolutional Network for Filipino Sign Language Recognition

> **For GitHub Copilot:** Follow each guide file in order. Every file contains exact file paths, code to write, and commands to run. Do not skip sections.

---

## Project Context

This project extends the baseline **HA-GCN** (Song et al., 2025) by adding a parallel **Facial Graph Stream** to capture Non-Manual Signals (NMS) — mouth shape, eyebrow movement, head orientation — alongside the existing hand-aware streams. The result is a three-stream multimodal architecture:

| Stream | Input | Nodes |
|--------|-------|-------|
| Joint Stream | Raw 3D joint coordinates | 42 hand + 7 body = 49 nodes |
| Bone Stream | Bone vectors between joints | 42 hand + 7 body = 49 nodes |
| Facial NMS Stream | Selected facial landmarks | 20 facial nodes |

---

## Repository Structure (Target State)

```
RM-HF.../
├── DATASET/
│   ├── FSL-105/                  # ~105 classes, ~20 videos/class
│   └── WLASL/                    # Pre-training dataset
│
├── HA-SLR-GCN/                   # ORIGINAL — do NOT modify
│   └── Code/
│
├── HFA-SLR-GCN/                  # YOUR NEW MODEL — work here
│   └── Code/
│       ├── data/
│       │   ├── extract_landmarks.py
│       │   ├── build_dataset.py
│       │   └── augment.py
│       ├── graph/
│       │   ├── hand_graph.py
│       │   └── facial_graph.py
│       ├── model/
│       │   ├── hfa_gcn.py
│       │   ├── ha_gcn_layer.py
│       │   ├── facial_gcn_layer.py
│       │   ├── dropgraph.py
│       │   └── fusion.py
│       ├── feeders/
│       │   └── feeder.py
│       ├── processor/
│       │   └── processor.py
│       ├── config/
│       │   ├── fsl105_joint.yaml
│       │   ├── fsl105_bone.yaml
│       │   └── fsl105_facial.yaml
│       └── utils/
│           ├── loss.py
│           └── metrics.py
│
├── main.py
├── requirements.txt
└── venv/
```

---

## Implementation Guide Files — Read In Order

| # | File | What It Covers |
|---|------|---------------|
| 01 | [01_environment_setup.md](01_environment_setup.md) | Python env, pip installs, CUDA check |
| 02 | [02_dataset_preparation.md](02_dataset_preparation.md) | FSL-105 and WLASL folder layout, verification |
| 03 | [03_landmark_extraction.md](03_landmark_extraction.md) | MediaPipe Holistic — extract 49 + 20 nodes to `.npy` |
| 04 | [04_graph_construction.md](04_graph_construction.md) | Build SH, PH, FG adjacency matrices |
| 05 | [05_model_architecture.md](05_model_architecture.md) | HFA-GCN layer, full model assembly |
| 06 | [06_dropgraph.md](06_dropgraph.md) | Adaptive DropGraph implementation |
| 07 | [07_multistream_fusion.md](07_multistream_fusion.md) | Bone stream prep, stream fusion strategies |
| 08 | [08_feeder_and_config.md](08_feeder_and_config.md) | PyTorch Dataset/DataLoader, YAML configs |
| 09 | [09_transfer_learning.md](09_transfer_learning.md) | Stage 1: WLASL pre-train → Stage 2: FSL-105 fine-tune |
| 10 | [10_training_procedure.md](10_training_procedure.md) | SGD, warm-up LR, early stopping, logging |
| 11 | [11_evaluation.md](11_evaluation.md) | Top-1/Top-3 accuracy, F1, confusion matrix, FLOPs |
| 12 | [12_ablation_checklist.md](12_ablation_checklist.md) | Ablation experiments to run and report |

---

## Quick Start (After Reading All Guides)

```bash
# 1. Activate environment
source venv/bin/activate

# 2. Extract landmarks from FSL-105 videos
python HFA-SLR-GCN/Code/data/extract_landmarks.py \
  --video_dir DATASET/FSL-105 \
  --output_dir DATASET/FSL-105-skeleton \
  --num_face_nodes 20

# 3. Build multi-stream data
python HFA-SLR-GCN/Code/data/build_dataset.py \
  --input_dir DATASET/FSL-105-skeleton \
  --output_dir DATASET/FSL-105-processed

# 4. Stage 1: Pre-train on WLASL
python main.py --config HFA-SLR-GCN/Code/config/wlasl_pretrain.yaml

# 5. Stage 2: Fine-tune on FSL-105
python main.py --config HFA-SLR-GCN/Code/config/fsl105_joint.yaml \
  --weights output/wlasl_pretrain/best.pt

# 6. Evaluate
python main.py --config HFA-SLR-GCN/Code/config/fsl105_joint.yaml \
  --phase test --weights output/fsl105/best.pt
```

---

## Key Design Decisions

### Why 20 facial nodes (not 468)?
MediaPipe generates 468 facial mesh points. Using all of them would create **10× more facial nodes than hand nodes (42)**, causing the facial stream to mathematically dominate and drown out hand features. The 20 selected nodes strictly cover grammatically meaningful NMS regions: **mouth (8), eyebrows (6), eye corners (4), nose tip (1), chin (1)**.

### Why 3 streams (not 4)?
The original HA-GCN uses Joint + Joint-Motion + Bone + Bone-Motion (4 streams). Per Song et al. (2025), adding the motion streams improves accuracy by <1% but **quadruples parameters** from 3.48M to 13.92M. This study uses Joint + Bone + Facial NMS to balance accuracy and portability for low-resource FSL.

### Propagation Formula
```
f_out = Σ_k W_k * f_in * (A_k + B_k + α*SH_k + β*PH_k + λ*FG_k)
```
- `A_k` — physical body adjacency (fixed)
- `B_k` — learned attention (adaptive)
- `SH_k` — structured hand graph (physical hand connections)
- `PH_k` — parameterized hand graph (learned non-physical dependencies)
- `FG_k` — facial graph (for NMS stream only)
- `α, β, λ` — learnable per-layer scalar coefficients
# 01 — Environment Setup

> **Copilot Task:** Verify Python environment, install all dependencies, confirm CUDA is available.

---

## Step 1.1 — Python Version Check

```bash
python --version
# Required: Python 3.8, 3.9, or 3.10
# Do NOT use 3.11+ (MediaPipe incompatibilities)
```

---

## Step 1.2 — Activate Virtual Environment

The project root has a `venv/` folder already. Activate it:

```bash
# From the project root (RM-HF-... folder)
source venv/bin/activate          # Linux/Mac
# OR
venv\Scripts\activate             # Windows
```

If venv is missing or broken:
```bash
python -m venv venv
source venv/bin/activate
```

---

## Step 1.3 — Install Dependencies

Write this to `requirements.txt` in the project root (replace existing content):

```text
# Core deep learning
torch==2.1.0
torchvision==0.16.0
torchaudio==2.1.0

# Pose estimation / landmark extraction
mediapipe==0.10.9
opencv-python==4.9.0.80

# Numerical / data
numpy==1.24.4
scipy==1.11.4
scikit-learn==1.4.0

# Configuration
PyYAML==6.0.1

# Logging & visualization
tensorboard==2.15.1
matplotlib==3.8.2
seaborn==0.13.2
tqdm==4.66.1

# Efficiency profiling
thop==0.1.1.post2209072238        # FLOPs counter

# Optional but recommended
einops==0.7.0                     # Tensor reshaping
```

Install:
```bash
pip install -r requirements.txt
```

---

## Step 1.4 — Install PyTorch with CUDA

Check your CUDA version first:
```bash
nvcc --version
# or
nvidia-smi
```

Then install the matching PyTorch:

| CUDA Version | Install Command |
|---|---|
| CUDA 11.8 | `pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118` |
| CUDA 12.1 | `pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121` |
| CPU only | `pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cpu` |

---

## Step 1.5 — Verify Installation

Run this verification script (save as `verify_env.py` in project root):

```python
# verify_env.py
import sys
import torch
import cv2
import mediapipe
import numpy as np
import yaml
from thop import profile

print(f"Python:     {sys.version}")
print(f"PyTorch:    {torch.__version__}")
print(f"CUDA avail: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU:        {torch.cuda.get_device_name(0)}")
    print(f"VRAM:       {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
print(f"OpenCV:     {cv2.__version__}")
print(f"MediaPipe:  {mediapipe.__version__}")
print(f"NumPy:      {np.__version__}")
print("\n✅ All dependencies installed correctly.")
```

```bash
python verify_env.py
```

Expected output (example):
```
Python:     3.9.18
PyTorch:    2.1.0+cu118
CUDA avail: True
GPU:        NVIDIA GeForce RTX 3060
VRAM:       12.0 GB
OpenCV:     4.9.0
MediaPipe:  0.10.9
NumPy:      1.24.4

✅ All dependencies installed correctly.
```

---

## Step 1.6 — Initialize HFA-SLR-GCN Package Structure

Create the following `__init__.py` files so Python treats subdirs as packages.

```bash
# Run from project root
touch HFA-SLR-GCN/Code/__init__.py
touch HFA-SLR-GCN/Code/data/__init__.py
touch HFA-SLR-GCN/Code/graph/__init__.py
touch HFA-SLR-GCN/Code/model/__init__.py
touch HFA-SLR-GCN/Code/feeders/__init__.py
touch HFA-SLR-GCN/Code/processor/__init__.py
touch HFA-SLR-GCN/Code/config/__init__.py
touch HFA-SLR-GCN/Code/utils/__init__.py
```

Also create the directories if they don't exist:
```bash
mkdir -p HFA-SLR-GCN/Code/data
mkdir -p HFA-SLR-GCN/Code/graph
mkdir -p HFA-SLR-GCN/Code/model
mkdir -p HFA-SLR-GCN/Code/feeders
mkdir -p HFA-SLR-GCN/Code/processor
mkdir -p HFA-SLR-GCN/Code/config
mkdir -p HFA-SLR-GCN/Code/utils
mkdir -p output/fsl105
mkdir -p output/wlasl_pretrain
mkdir -p logs
```

---

## Checklist Before Moving to Guide 02

- [ ] `python --version` shows 3.8–3.10
- [ ] `venv` is activated
- [ ] `pip install -r requirements.txt` completed without errors
- [ ] `python verify_env.py` passes
- [ ] All `HFA-SLR-GCN/Code/` subdirectories created

➡️ **Next: [02_dataset_preparation.md](02_dataset_preparation.md)**
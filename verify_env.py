import sys

import cv2
import mediapipe
import numpy as np
import torch
import yaml
from thop import profile


print(f"Python:     {sys.version}")
print(f"PyTorch:    {torch.__version__}")
print(f"CUDA avail: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU:        {torch.cuda.get_device_name(0)}")
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"VRAM:       {vram_gb:.1f} GB")
print(f"OpenCV:     {cv2.__version__}")
print(f"MediaPipe:  {mediapipe.__version__}")
print(f"NumPy:      {np.__version__}")
print("\nOK All dependencies installed correctly.")

_ = yaml
_ = profile

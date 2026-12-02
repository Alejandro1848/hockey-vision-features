"""Inferencia local HockeyAI. Todas las cachés permanecen en el proyecto."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for name, subdir in {
    "YOLO_CONFIG_DIR": "ultralytics",
    "MPLCONFIGDIR": "matplotlib",
    "HF_HOME": "huggingface",
    "TORCH_HOME": "torch",
    "XDG_CACHE_HOME": "xdg",
}.items():
    directory = ROOT / ".cache" / subdir
    directory.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault(name, str(directory))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_OFFLINE", "true")

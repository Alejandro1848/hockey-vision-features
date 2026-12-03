"""Validate inference parameters and share CLI arguments across single and batch commands."""
import argparse
from dataclasses import dataclass
from pathlib import Path
from src import ROOT

WEIGHTS = ROOT / "models" / "HockeyAI_model_weight.pt"
INPUT_DIR = ROOT / "videos" / "input"
OUTPUT_DIR = ROOT / "results"
EXTENSIONS = {".mp4", ".mov", ".webm", ".ogv", ".avi", ".mkv", ".m4v", ".mpg", ".mpeg"}


@dataclass(frozen=True)
class Config:
    imgsz: int = 640
    conf: float = 0.25
    device: str = "auto"
    stride: int = 1
    max_frames: int | None = None
    save_video: bool = True
    save_csv: bool = True
    save_json: bool = True

    def __post_init__(self):
        if self.imgsz <= 0 or self.imgsz % 32:
            raise ValueError("imgsz must be positive and divisible by 32 (640, 960, 1280).")
        if not 0 <= self.conf <= 1:
            raise ValueError("conf must be between 0 and 1.")
        if self.device not in {"auto", "mps", "cpu"}:
            raise ValueError("device must be auto, mps or cpu. CUDA is unsupported.")
        if self.stride < 1 or (self.max_frames is not None and self.max_frames < 1):
            raise ValueError("stride and max-frames must be positive.")


def common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, help="Maximum number of inferred frames.")
    for flag in ("video", "csv", "json"):
        parser.add_argument(f"--save-{flag}", action=argparse.BooleanOptionalAction, default=True)


def from_args(args: argparse.Namespace) -> Config:
    return Config(**{key: getattr(args, key) for key in Config.__dataclass_fields__})

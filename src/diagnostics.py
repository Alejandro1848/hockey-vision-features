"""Inspect the environment, weights and MPS without a video."""
import argparse
import importlib.metadata
import platform
import shutil
from pathlib import Path
from src.model import probe_mps, verify_weights
from src.export import save_json


def main() -> int:
    parser = argparse.ArgumentParser(description="Check Python, dependencies, MPS and model weights")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    packages = ["torch", "torchvision", "ultralytics", "opencv-python", "huggingface_hub", "numpy", "pandas", "pytest"]
    report = {"python": platform.python_version(), "architecture": platform.machine(), "macos": platform.mac_ver()[0],
              "dependencies": {name: importlib.metadata.version(name) for name in packages},
              "mps": probe_mps(), "disk_free_bytes": shutil.disk_usage(Path.cwd()).free}
    try:
        report["model"] = verify_weights()
    except (ValueError, FileNotFoundError) as exc:
        report["model_error"] = str(exc)
    import json
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        save_json(args.output, report)
    return 0 if "model" in report else 1


if __name__ == "__main__":
    raise SystemExit(main())

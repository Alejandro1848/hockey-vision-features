"""Compatibility entry point for src.batch_inference."""
if __package__ in {None, ""}:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.batch_inference import main


if __name__ == "__main__":
    raise SystemExit(main())

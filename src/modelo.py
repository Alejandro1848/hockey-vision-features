"""Compatibility entry point for src.model."""
if __package__ in {None, ""}:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model import main, probe_mps


if __name__ == "__main__":
    raise SystemExit(main())

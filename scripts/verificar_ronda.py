"""Compatibility entry point for scripts.verify_batch."""
if __package__ in {None, ""}:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.verify_batch import main


if __name__ == "__main__":
    raise SystemExit(main())

"""Compatibility entry point for scripts.generate_features."""
if __package__ in {None, ""}:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.generate_features import main


if __name__ == "__main__":
    raise SystemExit(main())

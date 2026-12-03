"""Compatibility entry point for scripts.verify_feature_frames."""
if __package__ in {None, ""}:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.verify_feature_frames import main
from src.legacy_cli import arguments


if __name__ == "__main__":
    raise SystemExit(main(arguments(
        {
            '--segundos': '--seconds',
        }
    )))

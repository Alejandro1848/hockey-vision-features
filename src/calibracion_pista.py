"""Compatibility entry point for src.rink_calibration."""
if __package__ in {None, ""}:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rink_calibration import main
from src.legacy_cli import arguments


if __name__ == "__main__":
    raise SystemExit(main(arguments(
        {
            '--salida': '--output',
            '--calibracion': '--calibration',
        },
        {'extraer': 'extract', 'marcar': 'mark', 'verificar': 'verify'}
    )))

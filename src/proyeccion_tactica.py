"""Compatibility entry point for src.tactical_projection."""
if __package__ in {None, ""}:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tactical_projection import main
from src.legacy_cli import arguments


if __name__ == "__main__":
    raise SystemExit(main(arguments(
        {
            '--resultados': '--results',
            '--calibracion': '--calibration',
            '--inicio-s': '--start-s',
            '--fin-s': '--end-s',
            '--salida': '--output',
            '--reusar': '--reuse',
            '--umbral-alineacion': '--alignment-threshold',
            '--min-inliers-camara': '--min-camera-inliers',
            '--min-ratio-camara': '--min-camera-ratio',
            '--sin-video': '--no-video',
        }
    )))

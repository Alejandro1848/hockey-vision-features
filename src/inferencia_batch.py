"""Validación y procesamiento secuencial de todos los videos compatibles."""
if __package__ in {None, ""}:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import logging
import time
from pathlib import Path
from src.configuracion import INPUT_DIR, OUTPUT_DIR, Config, common_arguments, from_args
from src.inferencia import process_video, reserve_output
from src.metricas import write_comparison
from src.modelo import Detector, select_device
from src.procesamiento_video import discover_videos, validate_video
from src.exportacion import save_json

LOGGER = logging.getLogger(__name__)


def inspect_inputs(directory: Path, full: bool = False) -> list[dict]:
    reports = []
    for path in discover_videos(directory):
        try:
            reports.append({"valid": True, **validate_video(path, full)})
        except Exception as exc:
            reports.append({"video": path.name, "input_path": str(path.resolve()), "valid": False, "error": str(exc)})
    return reports


def process_batch(directory: Path, output: Path, config: Config, min_videos: int = 1) -> list[dict]:
    validations = inspect_inputs(directory, full=True)
    valid = [report for report in validations if report["valid"]]
    if len(valid) < min_videos:
        raise ValueError(f"Se requieren {min_videos} videos válidos; encontrados {len(valid)}. {validations}")
    stems = [Path(report["input_path"]).stem for report in valid]
    if len(stems) != len(set(stems)):
        raise ValueError("Dos entradas comparten nombre base; renómbralas para separar sus resultados.")
    reserve_output(output)
    device, warnings = select_device(config.device)
    load_start = time.perf_counter()
    detector = Detector(device)
    detector.warmup(config)
    setup_seconds = time.perf_counter() - load_start
    reports = []
    interrupted = False
    for validation in validations:
        if not validation["valid"]:
            reports.append({"video": validation["video"], "status": "failed_validation",
                            "errors": [validation["error"]]})
            LOGGER.error("%s: %s", validation["video"], validation["error"])
            continue
        path = Path(validation["input_path"])
        destination = output / path.stem
        try:
            report = process_video(path, destination, config, detector, warnings)
        except (Exception, KeyboardInterrupt) as exc:
            metrics = destination / "metricas.json"
            report = getattr(exc, "hockeyai_report", None)
            if report is None:
                report = json.loads(metrics.read_text()) if metrics.exists() else {
                    "video": path.name, "status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                    "errors": [str(exc)]}
            LOGGER.error("%s: %s", path.name, report.get("errors"))
            interrupted = isinstance(exc, KeyboardInterrupt)
        reports.append(report)
        if interrupted:
            break
    write_comparison(reports, output)
    save_json(output / "ejecucion.json", {"model_load_and_warmup_seconds": setup_seconds,
              "validation": validations, "device": device, "interrupted": interrupted,
              "successful_videos": [r["video"] for r in reports if r["status"] in {"completed", "limited"}]})
    if interrupted:
        raise KeyboardInterrupt
    return reports


def main() -> int:
    parser = argparse.ArgumentParser(description="Lotes HockeyAI o inspección sin inferencia")
    parser.add_argument("--input", type=Path, default=INPUT_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--list-only", action="store_true", help="Solo valida videos, sin cargar el modelo.")
    parser.add_argument("--validate-full", action="store_true", help="Decodifica todo al listar; sin inferencia.")
    parser.add_argument("--min-videos", type=int, default=1)
    common_arguments(parser)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        if args.min_videos < 1:
            raise ValueError("min-videos debe ser positivo.")
        if args.list_only:
            reports = inspect_inputs(args.input, args.validate_full)
            print(json.dumps(reports, indent=2, ensure_ascii=False))
            LOGGER.info("Videos válidos: %d; mínimo solicitado: %d", sum(r["valid"] for r in reports), args.min_videos)
            return 0 if sum(r["valid"] for r in reports) >= args.min_videos else 1
        reports = process_batch(args.input, args.output, from_args(args), args.min_videos)
        for report in reports:
            LOGGER.info("%s: %s", report["video"], report["status"])
        return 0 if all(r["status"] in {"completed", "limited"} for r in reports) else 1
    except KeyboardInterrupt:
        LOGGER.warning("Lote interrumpido; no se procesan más entradas.")
        return 130
    except Exception as exc:
        LOGGER.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

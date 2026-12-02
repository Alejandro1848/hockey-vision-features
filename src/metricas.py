"""Métricas operativas; no estima precisión sin anotaciones de referencia."""
import csv
from pathlib import Path
from src.modelo import canonical_class


def processing_fps(frames: int, seconds: float) -> float:
    return frames / seconds if seconds > 0 else 0.0


def write_comparison(reports: list[dict], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for report in reports:
        row = {key: report.get(key) for key in (
            "video", "status", "source_fps", "duration_seconds", "processed_frames", "processing_seconds",
            "inference_seconds", "effective_fps", "device", "imgsz", "conf", "stride")}
        row["discarded_invalid_boxes"] = report.get("discarded_invalid_boxes", 0)
        row["resolution"] = "x".join(map(str, report.get("resolution", [])))
        row["errors"] = " | ".join(report.get("errors", []))
        row["warnings"] = " | ".join(report.get("warnings", []))
        for name, count in report.get("detections_by_class", {}).items():
            name = canonical_class(name)
            row[f"detections_{name}"] = count
            row[f"per_100_frames_{name}"] = 100 * count / report["processed_frames"] if report.get("processed_frames") else 0
        rows.append(row)
    fields = list(dict.fromkeys(key for row in rows for key in row)) or ["video", "status", "errors"]
    # El llamador proporciona una carpeta nueva para evitar sobreescritura accidental.
    with (directory / "comparativa.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    labels = {"resolution": "Resolución original", "duration_seconds": "Duración (s)",
              "source_fps": "FPS originales", "processed_frames": "Fotogramas procesados",
              "processing_seconds": "Tiempo de procesamiento (s)", "effective_fps": "FPS efectivos",
              "detections_Players": "Detecciones de jugadores", "detections_Goaltender": "Detecciones de porteros",
              "detections_Referee": "Detecciones de árbitros", "detections_Puck": "Detecciones del puck",
              "errors": "Errores", "warnings": "Advertencias"}
    def cell(value):
        return str(value if value is not None else "—").replace("|", "\\|").replace("\n", " ")
    lines = ["# Comparación de inferencia", "", "| Métrica | " + " | ".join(cell(r["video"]) for r in rows) + " |",
             "|---|" + "---|" * len(rows)]
    for key, label in labels.items():
        lines.append("| " + label + " | " + " | ".join(cell(r.get(key)) for r in rows) + " |")
    lines += ["", "Las detecciones son acumuladas, no objetos únicos. Más detecciones y mayor confianza no prueban mayor precisión.",
              "CSV incluye detecciones por cada 100 fotogramas inferidos. No se calculan mAP, precision ni recall sin referencias.",
              "Los tiempos por video excluyen carga del modelo y calentamiento; incluyen lectura, dibujo y exportación.", ""]
    with (directory / "comparativa.md").open("x", encoding="utf-8") as handle:
        handle.write("\n".join(lines))

"""Operational video metrics and batch comparison."""
import csv
from pathlib import Path
from src.model import canonical_class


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
    # The caller supplies a fresh output folder.
    with (directory / "comparison.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    labels = {"resolution": "Original resolution", "duration_seconds": "Duration (s)",
              "source_fps": "Source FPS", "processed_frames": "Processed frames",
              "processing_seconds": "Processing time (s)", "effective_fps": "Effective FPS",
              "detections_Players": "Player detections", "detections_Goaltender": "Goaltender detections",
              "detections_Referee": "Referee detections", "detections_Puck": "Puck detections",
              "errors": "Errors", "warnings": "Warnings"}
    def cell(value):
        return str(value if value is not None else "—").replace("|", "\\|").replace("\n", " ")
    lines = ["# Inference comparison", "", "| Metric | " + " | ".join(cell(r["video"]) for r in rows) + " |",
             "|---|" + "---|" * len(rows)]
    for key, label in labels.items():
        lines.append("| " + label + " | " + " | ".join(cell(r.get(key)) for r in rows) + " |")
    lines += ["", "Counts accumulate across frames. Detection counts and model confidence alone cannot establish accuracy.",
              "The CSV includes detections per 100 inferred frames. Accuracy metrics require labeled reference data.",
              "Per-video times include decoding, rendering and export. Shared model loading and warmup are timed separately.", ""]
    with (directory / "comparison.md").open("x", encoding="utf-8") as handle:
        handle.write("\n".join(lines))

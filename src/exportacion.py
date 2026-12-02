"""CSV incremental y JSON estricto; ninguna detección se acumula en RAM."""
import csv
import json
import math
from collections import Counter
from pathlib import Path

COLUMNS = ["video", "frame_id", "timestamp_seconds", "class_id", "class_name", "confidence",
           "x1", "y1", "x2", "y2", "center_x", "center_y", "width", "height"]


def discard_invalid_boxes(result) -> dict[str, int]:
    """Retira cajas sin área o no finitas antes de dibujar, exportar y contar."""
    import torch
    if result.boxes is None:
        return {}
    data = result.boxes.data
    valid = torch.isfinite(data).all(dim=1) & (data[:, 2] > data[:, 0]) & (data[:, 3] > data[:, 1])
    rejected = data[~valid]
    if not len(rejected):
        return {}
    counts = Counter()
    for class_value in rejected[:, -1].cpu().tolist():
        label = result.names.get(int(class_value), "unknown") if math.isfinite(class_value) else "unknown"
        counts[label] += 1
    result.update(boxes=data[valid])
    return dict(counts)


def detection_rows(result, video: str, frame_id: int, timestamp: float):
    if result.boxes is None:
        return
    # Una única transferencia de cajas por fotograma a CPU.
    for x1, y1, x2, y2, confidence, class_value in result.boxes.data.cpu().tolist():
        class_id = int(class_value)
        yield dict(zip(COLUMNS, [video, frame_id, timestamp, class_id, result.names[class_id], confidence,
                                x1, y1, x2, y2, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]))


class DetectionCSV:
    def __init__(self, path: Path):
        self.handle = path.open("x", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.handle, fieldnames=COLUMNS)
        self.writer.writeheader()

    def write(self, row: dict) -> None:
        self.writer.writerow(row)

    def close(self) -> None:
        self.handle.close()


def save_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)

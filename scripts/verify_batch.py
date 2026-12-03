"""Audit saved results and verify original video hashes without repeating inference."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
import cv2
from src.configuration import OUTPUT_DIR
from src.export import COLUMNS, save_json
from src.model import sha256
from src.legacy_data import input_file, LEGACY_FILES
from src.video_io import validate_video


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def audit(folder: Path, baseline: dict, samples: bool, sample_folder: Path) -> dict:
    report = json.loads(input_file(folder, "metrics.json").read_text())
    video = report["video"]
    require(report["status"] == "completed" and not report["errors"], f"{video}: incomplete or failed run")
    require(report["processed_frames"] == report["decoded_frames"] == report["total_frames"], f"{video}: incomplete frame counts")
    # A full audit requires stride one and all three output formats.
    require(report["stride"] == 1, "A complete audit requires stride=1")
    width, height = report["resolution"]
    counts, frame_counts = Counter(), Counter()
    confidence_sum = defaultdict(float)
    previous_frame, previous_timestamp = -1, -1.0
    deviation = 0.0
    with input_file(folder, "detections.csv").open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        require(reader.fieldnames == COLUMNS, f"{video}: incorrect CSV schema")
        for line, row in enumerate(reader, 2):
            location = f"{video}, CSV line {line}"
            frame, timestamp = int(row["frame_id"]), float(row["timestamp_seconds"])
            label, class_id, confidence = row["class_name"], row["class_id"], float(row["confidence"])
            require(row["video"] == video and report["classes"][class_id] == label, f"{location}: video or class mismatch")
            require(0 <= frame < report["total_frames"] and previous_frame <= frame, f"{location}: invalid frame index")
            require(math.isfinite(timestamp) and timestamp >= max(previous_timestamp, 0), f"{location}: invalid timestamp")
            require(math.isfinite(confidence) and report["conf"] <= confidence <= 1, f"{location}: invalid confidence")
            x1, y1, x2, y2 = [float(row[key]) for key in ("x1", "y1", "x2", "y2")]
            require(0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height, f"{location}: out-of-bounds or zero-area box")
            geometry = {"center_x": (x1 + x2) / 2, "center_y": (y1 + y2) / 2, "width": x2 - x1, "height": y2 - y1}
            for key, expected in geometry.items():
                require(abs(float(row[key]) - expected) < 1e-5, f"{location}: {key} inconsistent")
            counts[label] += 1
            frame_counts[frame] += 1
            confidence_sum[label] += confidence
            previous_frame, previous_timestamp = frame, timestamp
            deviation = max(deviation, abs(timestamp - frame / report["source_fps"]))
    expected = {key: value for key, value in report["detections_by_class"].items() if value}
    require(dict(counts) == expected, f"{video}: CSV and metrics disagree")
    encoded = validate_video(input_file(folder, "annotated_video.mp4"), full=True)
    require(encoded["resolution"] == report["resolution"], f"{video}: output resolution mismatch")
    require(encoded["validated_frames"] == report["processed_frames"] == report["written_frames"], f"{video}: incomplete output")
    require(encoded["source_fps"] == report["source_fps"], f"{video}: output FPS mismatch")
    require(abs(encoded["duration_seconds"] - report["duration_seconds"]) < 1e-6, f"{video}: duration mismatch")
    original_path = Path(report["input_path"])
    current_hash = sha256(original_path)
    original_unchanged = None
    if video in baseline:
        original = baseline[video]
        original_unchanged = current_hash == original["sha256_before"] and original_path.stat().st_size == original["size_bytes"]
        require(original_unchanged, f"{video}: the original video changed since the baseline was recorded")
    sample_frames = []
    if samples:
        sample_folder.mkdir(parents=True, exist_ok=True)
        total = report["total_frames"]
        sample_frames = sorted(set([0, total // 4, total // 2, 3 * total // 4, total - 1]))
        capture = cv2.VideoCapture(str(input_file(folder, "annotated_video.mp4")))
        try:
            for frame in sample_frames:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, image = capture.read()
                require(ok, f"{video}: could not extract sample {frame}")
                size = (min(width, 1920), round(height * min(width, 1920) / width))
                target = sample_folder / f"{folder.name}_frame_{frame:04d}.jpg"
                require(cv2.imwrite(str(target), cv2.resize(image, size)), f"Could not save {target}")
        finally:
            capture.release()
    return {"video": video, "passed": True, "csv_rows": sum(counts.values()),
            "frames_with_detections": len(frame_counts), "frames_without_detections": report["processed_frames"] - len(frame_counts),
            "mean_confidence_by_class": {label: confidence_sum[label] / count for label, count in counts.items()},
            "maximum_timestamp_deviation_from_nominal_seconds": deviation, "annotated_video": encoded,
            "original_sha256": current_hash, "original_unchanged": original_unchanged, "visual_sample_frames": sample_frames}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--baseline", type=Path, help="Baseline input hash manifest")
    parser.add_argument("--samples", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    try:
        baseline = {}
        if args.baseline:
            baseline = {item["video"]: item for item in json.loads(args.baseline.read_text())["videos"]}
        folders = sorted({path.parent for name in ("metrics.json", LEGACY_FILES["metrics.json"])
                          for path in args.results.glob(f"*/{name}")})
        require(bool(folders), "No individual video outputs to audit")
        checks = [audit(folder, baseline, args.samples, args.results / "visual_review") for folder in folders]
        save_json(args.results / "verification.json", {"all_passed": True, "checks": checks})
        print(json.dumps(checks, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

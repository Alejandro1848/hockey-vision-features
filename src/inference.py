"""Single-video command and streaming inference loop."""
if __package__ in {None, ""}:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import logging
import math
import time
from pathlib import Path
import cv2
from src.configuration import Config, OUTPUT_DIR, common_arguments, from_args
from src.export import DetectionCSV, detection_rows, discard_invalid_boxes, save_json
from src.metrics import processing_fps
from src.model import Detector, select_device, synchronize
from src.video_io import conversion_command, create_writer, metadata, open_video

LOGGER = logging.getLogger(__name__)


def reserve_output(output: Path) -> None:
    if output.exists() and any(item.name not in {".gitkeep", ".DS_Store"} for item in output.iterdir()):
        raise FileExistsError(f"Output directory is occupied: {output}. Choose a new output directory.")
    output.mkdir(parents=True, exist_ok=True)


def process_video(path: Path, output: Path, config: Config, detector: Detector | None = None,
                  device_warnings: list[str] | None = None) -> dict:
    capture = open_video(path)
    try:
        info = metadata(capture, path)
        if detector is None:
            device, device_warnings = select_device(config.device)
            detector = Detector(device)
            detector.warmup(config)
        reserve_output(output)
    except BaseException:
        capture.release()
        raise
    report = {**info, "processed_frames": 0, "decoded_frames": 0, "written_frames": 0,
              "device": detector.device, "imgsz": config.imgsz, "conf": config.conf,
              "stride": config.stride, "batch": 1, "half": False, "rect": False,
              "max_frames": config.max_frames, "status": "completed", "inference_seconds": 0.0,
              "detections_by_class": {name: 0 for name in detector.names.values()},
              "discarded_invalid_boxes_by_class": {},
              "errors": [], "warnings": list(device_warnings or []),
              "model": detector.provenance, "classes": detector.names,
              "timestamp_basis": "OpenCV PTS when monotonic; otherwise frame_id/source_fps",
              "timing_scope": "loop including decoding, inference, annotation, export and resource finalization; excludes model load/warmup"}
    csv_output = writer = None
    started = time.perf_counter()
    last_timestamp = -1.0
    fallback_used = False
    caught = None
    try:
        if config.save_csv:
            csv_output = DetectionCSV(output / "detections.csv")
        if config.save_video:
            writer = create_writer(output / "annotated_video.mp4", info["source_fps"] / config.stride, info["resolution"])
            report["output_fps"] = info["source_fps"] / config.stride
            report["warnings"].append("Silent mp4v video at constant source FPS divided by stride. Variable frame rates are approximated.")
        while True:
            if config.max_frames is not None and report["processed_frames"] >= config.max_frames:
                report["status"] = "limited"
                break
            ok, frame = capture.read()
            if not ok:
                if not report["decoded_frames"]:
                    raise ValueError(f"Video contains no decodable frames. {conversion_command(path)}")
                if info["total_frames"] and report["decoded_frames"] < info["total_frames"]:
                    raise ValueError(f"Premature end of video: {report['decoded_frames']}/{info['total_frames']} frames. "
                                     f"{conversion_command(path)}")
                break
            frame_id = report["decoded_frames"]
            report["decoded_frames"] += 1
            pts = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if not math.isfinite(pts) or pts < 0 or pts <= last_timestamp:
                pts = max(frame_id / info["source_fps"], last_timestamp + 1 / info["source_fps"])
                fallback_used = True
            last_timestamp = pts
            if frame_id % config.stride:
                continue
            synchronize(detector.device)
            inference_start = time.perf_counter()
            result = detector.predict(frame, config)
            synchronize(detector.device)
            report["inference_seconds"] += time.perf_counter() - inference_start
            for label, count in discard_invalid_boxes(result).items():
                rejected = report["discarded_invalid_boxes_by_class"]
                rejected[label] = rejected.get(label, 0) + count
            for row in detection_rows(result, path.name, frame_id, pts):
                report["detections_by_class"][row["class_name"]] += 1
                if csv_output:
                    csv_output.write(row)
            if writer:
                writer.write(result.plot(labels=True, conf=True, line_width=2))
                report["written_frames"] += 1
            report["processed_frames"] += 1
            if report["processed_frames"] == 1 or report["processed_frames"] % 30 == 0:
                LOGGER.info("%s: %d inferred, %d/%s original frames read", path.name,
                            report["processed_frames"], report["decoded_frames"], info["total_frames"] or "?")
    except KeyboardInterrupt as exc:
        report["status"] = "interrupted"
        report["errors"].append("Interrupted by user. Partial results saved.")
        caught = exc
    except Exception as exc:
        report["status"] = "failed"
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        caught = exc
    finally:
        capture.release()
        if writer:
            writer.release()
        if csv_output:
            csv_output.close()
        if fallback_used:
            report["warnings"].append("Missing or nonmonotonic PTS. Some timestamps were estimated from nominal FPS.")
        report["discarded_invalid_boxes"] = sum(report["discarded_invalid_boxes_by_class"].values())
        if report["discarded_invalid_boxes"]:
            report["warnings"].append(f"Discarded {report['discarded_invalid_boxes']} nonfinite or zero-area boxes. "
                                      "The video, CSV and counts include only geometrically valid boxes.")
        report["processing_seconds"] = time.perf_counter() - started
        report["effective_fps"] = processing_fps(report["processed_frames"], report["processing_seconds"])
        if config.save_json:
            save_json(output / "metrics.json", report)
    if caught:
        caught.hockeyai_report = report
        raise caught
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run HockeyAI inference on a local video")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="Empty output directory for this video.")
    common_arguments(parser)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        report = process_video(args.input, args.output or OUTPUT_DIR / args.input.stem, from_args(args))
        LOGGER.info("%s: %d frames, %.2f effective FPS, status %s", args.input.name,
                    report["processed_frames"], report["effective_fps"], report["status"])
        return 0
    except KeyboardInterrupt:
        LOGGER.warning("Interrupted. Resources released. Check partial metrics.")
        return 130
    except Exception as exc:
        LOGGER.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

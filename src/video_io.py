"""Decode and validate video files sequentially."""
import math
import shlex
from pathlib import Path
import cv2
from src.configuration import EXTENSIONS


def conversion_command(path: Path) -> str:
    output = path.with_name(path.stem + "_compatible.mp4")
    return f"ffmpeg -n -i {shlex.quote(str(path))} -c:v libx264 -pix_fmt yuv420p -r 30 -c:a aac {shlex.quote(str(output))}"


def open_video(path: Path):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Video does not exist: {path}")
    if path.suffix.lower() not in EXTENSIONS:
        raise ValueError(f"Unsupported extension: {path.suffix}")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"OpenCV could not open {path}. File damaged or codec unavailable. "
                         f"FFmpeg conversion: {conversion_command(path)}")
    return capture


def metadata(capture, path: Path) -> dict:
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    raw_total = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    total = int(raw_total) if math.isfinite(raw_total) and raw_total > 0 else None
    if width <= 0 or height <= 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"Invalid video metadata for {path}. Check source FPS and resolution. "
                         f"Suggested conversion: {conversion_command(path)}")
    fourcc = int(capture.get(cv2.CAP_PROP_FOURCC))
    codec = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00") or None
    return {"video": path.name, "input_path": str(path.resolve()), "resolution": [width, height],
            "duration_seconds": total / fps if total else None, "source_fps": fps,
            "codec": codec, "total_frames": total, "backend": capture.getBackendName()}


def validate_video(path: Path, full: bool = False) -> dict:
    capture = open_video(path)
    try:
        report = metadata(capture, path)
        count = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame is None or frame.size == 0:
                raise ValueError(f"Empty frame in {path}")
            count += 1
            if not full:
                break
        if not count:
            raise ValueError(f"Could not decode any frames: {path}. {conversion_command(path)}")
        if full and report["total_frames"] and count < report["total_frames"]:
            raise ValueError(f"Incomplete decoding: {count}/{report['total_frames']}. {conversion_command(path)}")
        report["validated_frames"] = count
        report["validation"] = "full" if full else "first_frame"
        return report
    finally:
        capture.release()


def discover_videos(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {directory}")
    return sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in EXTENSIONS)


def create_writer(path: Path, fps: float, resolution: list[int]):
    width, height = resolution
    if width % 2 or height % 2:
        raise ValueError("The MP4 encoder needs even dimensions. Use --no-save-video or convert a copy.")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        writer.release()
        raise RuntimeError("Could not create an mp4v video. Use --no-save-video or check the OpenCV codecs.")
    return writer

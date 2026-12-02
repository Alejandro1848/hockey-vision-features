"""Decodificación secuencial y validación sin modificar las entradas."""
import math
import shlex
from pathlib import Path
import cv2
from src.configuracion import EXTENSIONS


def conversion_command(path: Path) -> str:
    output = path.with_name(path.stem + "_compatible.mp4")
    return f"ffmpeg -n -i {shlex.quote(str(path))} -c:v libx264 -pix_fmt yuv420p -r 30 -c:a aac {shlex.quote(str(output))}"


def open_video(path: Path):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"No existe el video: {path}")
    if path.suffix.lower() not in EXTENSIONS:
        raise ValueError(f"Extensión no admitida: {path.suffix}")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"OpenCV no puede abrir {path}; archivo dañado o códec no disponible. "
                         f"Si tienes FFmpeg: {conversion_command(path)}")
    return capture


def metadata(capture, path: Path) -> dict:
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    raw_total = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    total = int(raw_total) if math.isfinite(raw_total) and raw_total > 0 else None
    if width <= 0 or height <= 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"Metadatos inválidos en {path}; no se inventarán FPS ni resolución. "
                         f"Conversión sugerida: {conversion_command(path)}")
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
                raise ValueError(f"Fotograma vacío en {path}")
            count += 1
            if not full:
                break
        if not count:
            raise ValueError(f"No se decodifica ningún fotograma: {path}. {conversion_command(path)}")
        if full and report["total_frames"] and count < report["total_frames"]:
            raise ValueError(f"Decodificación incompleta: {count}/{report['total_frames']}. {conversion_command(path)}")
        report["validated_frames"] = count
        report["validation"] = "full" if full else "first_frame"
        return report
    finally:
        capture.release()


def discover_videos(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"No existe la carpeta de entrada: {directory}")
    return sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in EXTENSIONS)


def create_writer(path: Path, fps: float, resolution: list[int]):
    width, height = resolution
    if width % 2 or height % 2:
        raise ValueError("El codificador MP4 requiere dimensiones pares; usa --no-save-video o convierte una copia.")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        writer.release()
        raise RuntimeError("No se puede crear MP4 con mp4v. Usa --no-save-video y revisa los códecs de OpenCV.")
    return writer

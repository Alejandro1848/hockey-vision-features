"""Descarga verificable de una única fuente y selección real de MPS."""
if __package__ in {None, ""}:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from src.configuracion import WEIGHTS

REPO = "SimulaMet-HOST/HockeyAI"
REVISION = "438c4d6e430bcf0bb5eb048727fadac0cf6b1058"
FILENAME = "HockeyAI_model_weight.pt"
EXPECTED_CLASSES = {"Center Ice", "Faceoff Dots", "Goal Frame", "Goaltender", "Players", "Puck", "Referee"}
CLASS_LABELS = {"centriod": "Center Ice", "faceoff": "Faceoff Dots", "goal": "Goal Frame",
                "goalie": "Goaltender", "player": "Players", "puck": "Puck", "referee": "Referee"}


def canonical_class(label: str) -> str:
    return CLASS_LABELS.get(label, label)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_weights() -> dict:
    manifest_path = WEIGHTS.with_suffix(".json")
    if not WEIGHTS.is_file() or not WEIGHTS.stat().st_size or not manifest_path.is_file():
        raise FileNotFoundError("Faltan pesos o procedencia. Ejecuta python -m src.modelo --download.")
    manifest = json.loads(manifest_path.read_text())
    if manifest["repo_id"] != REPO or manifest["filename"] != FILENAME:
        raise ValueError("Los pesos no corresponden al repositorio oficial autorizado.")
    if WEIGHTS.stat().st_size != manifest["size_bytes"] or sha256(WEIGHTS) != manifest["sha256"]:
        raise ValueError("Integridad de pesos incorrecta: tamaño o SHA-256 no coincide.")
    return manifest


def download_weights() -> dict:
    from huggingface_hub import HfApi, hf_hub_download
    if WEIGHTS.exists():
        return verify_weights()
    info = HfApi().model_info(REPO, revision=REVISION, files_metadata=True)
    entry = next(item for item in info.siblings if item.rfilename == FILENAME)
    cached = Path(hf_hub_download(repo_id=REPO, filename=FILENAME, revision=info.sha))
    digest = sha256(cached)
    if not cached.stat().st_size or (entry.size and cached.stat().st_size != entry.size):
        raise ValueError("Descarga incompleta.")
    lfs_sha = entry.lfs.sha256 if entry.lfs else None
    if lfs_sha and digest != lfs_sha:
        raise ValueError("La descarga no coincide con SHA-256 publicado por Hugging Face.")
    manifest = {"repo_id": REPO, "filename": FILENAME, "revision": info.sha,
                "sha256": digest, "published_sha256": lfs_sha, "size_bytes": cached.stat().st_size}
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cached, WEIGHTS)
    WEIGHTS.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    return verify_weights()


def probe_mps() -> dict:
    import torch
    report = {"torch_version": torch.__version__, "is_built": torch.backends.mps.is_built(),
              "is_available": torch.backends.mps.is_available(), "tensor_ok": False, "error": None}
    if report["is_available"]:
        try:
            value = ((torch.ones(4, device="mps") + 2) ** 2).sum()
            torch.mps.synchronize()
            if value.cpu().item() != 36:
                raise RuntimeError("Resultado incorrecto de operación MPS.")
            report["tensor_ok"] = True
        except Exception as exc:
            report["error"] = str(exc)
    return report


def select_device(requested: str) -> tuple[str, list[str]]:
    if requested not in {"auto", "mps", "cpu"}:
        raise ValueError("Solo se admiten auto, mps y cpu.")
    if requested == "cpu":
        return "cpu", []
    report = probe_mps()
    if report["tensor_ok"]:
        return "mps", []
    message = f"MPS no disponible o no operativo: {report}"
    if requested == "mps":
        raise RuntimeError(message)
    return "cpu", [message + "; modo auto continúa en CPU."]


class Detector:
    def __init__(self, device: str):
        from ultralytics import YOLO
        self.provenance = verify_weights()
        self.model = YOLO(str(WEIGHTS), task="detect")
        self.names = {int(key): value for key, value in self.model.names.items()}
        if (len(self.names) != 7 or {canonical_class(name) for name in self.names.values()} != EXPECTED_CLASSES
                or set(self.names) != set(range(7))):
            raise ValueError(f"Clases inesperadas en el checkpoint: {self.names}")
        self.device = device

    def predict(self, frame, config):
        return self.model.predict(source=frame, device=self.device, imgsz=config.imgsz,
                                  conf=config.conf, batch=1, half=False, verbose=False,
                                  save=False, rect=False)[0]

    def warmup(self, config) -> None:
        import numpy as np
        self.predict(np.zeros((config.imgsz, config.imgsz, 3), dtype=np.uint8), config)
        synchronize(self.device)


def synchronize(device: str) -> None:
    if device == "mps":
        import torch
        torch.mps.synchronize()


def main() -> int:
    parser = argparse.ArgumentParser(description="Pesos oficiales y clases de HockeyAI")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    print(json.dumps(download_weights() if args.download else verify_weights(), indent=2))
    print("Clases cargadas:", Detector("cpu").names)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import csv
import json
import importlib
from pathlib import Path
import pytest
from src.configuration import Config
from src.export import COLUMNS, save_json
from src.inference import process_video
from src.batch_inference import inspect_inputs, process_batch
from src.metrics import processing_fps
from src.video_io import discover_videos, validate_video
from tests.conftest import FakeDetector


@pytest.mark.parametrize("name", ["torch", "torchvision", "ultralytics", "cv2", "huggingface_hub", "numpy", "pandas", "pytest"])
def test_imports(name):
    assert importlib.import_module(name)


@pytest.mark.parametrize("params", [{"device": "cuda"}, {"imgsz": 641}, {"imgsz": 0},
                                  {"stride": 0}, {"conf": 1.1}, {"max_frames": 0}])
def test_invalid_config(params):
    with pytest.raises(ValueError):
        Config(**params)


def test_device_fallback_and_explicit_failure(monkeypatch):
    from src import model
    monkeypatch.setattr(model, "probe_mps", lambda: {"tensor_ok": False})
    device, warnings = model.select_device("auto")
    assert device == "cpu" and warnings
    with pytest.raises(RuntimeError, match="MPS"):
        model.select_device("mps")
    assert model.select_device("cpu") == ("cpu", [])
    monkeypatch.setattr(model, "probe_mps", lambda: {"tensor_ok": True})
    assert model.select_device("auto") == ("mps", [])
    with pytest.raises(ValueError):
        model.select_device("cuda")


def test_mps_tensor_failure_auto(monkeypatch):
    import torch
    from src.model import probe_mps
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    def fail(*args, **kwargs):
        raise RuntimeError("test tensor failure")
    monkeypatch.setattr(torch, "ones", fail)
    report = probe_mps()
    assert not report["tensor_ok"] and "test tensor failure" in report["error"]


def test_metadata(make_video):
    report = validate_video(make_video(), full=True)
    assert report["resolution"] == [96, 64]
    assert report["total_frames"] == report["validated_frames"] == 7
    assert report["source_fps"] == pytest.approx(10)
    assert report["duration_seconds"] == pytest.approx(.7)


def test_invalid_paths(tmp_path):
    with pytest.raises(FileNotFoundError):
        validate_video(tmp_path / "missing.mp4")
    bad = tmp_path / "broken.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(ValueError, match="ffmpeg -n"):
        validate_video(bad)
    wrong = tmp_path / "input.txt"
    wrong.write_text("text")
    with pytest.raises(ValueError, match="Unsupported extension"):
        validate_video(wrong)
    with pytest.raises(FileNotFoundError):
        discover_videos(tmp_path / "missing_dir")


def test_stride_timestamps_csv_json_and_video(make_video, tmp_path, fake_detector):
    path = make_video()
    output = tmp_path / "out"
    report = process_video(path, output, Config(stride=2), fake_detector)
    rows = list(csv.DictReader((output / "detections.csv").open()))
    assert list(rows[0]) == COLUMNS
    assert [int(row["frame_id"]) for row in rows] == [0, 2, 4, 6]
    assert [float(row["timestamp_seconds"]) for row in rows] == pytest.approx([0, .2, .4, .6])
    assert float(rows[0]["center_x"]) == 20 and float(rows[0]["width"]) == 20
    assert float(rows[0]["center_y"]) == 26 and float(rows[0]["height"]) == 28
    saved = json.loads((output / "metrics.json").read_text())
    assert saved["processed_frames"] == 4 and saved["detections_by_class"]["Players"] == 4
    assert saved["source_fps"] == 10 and saved["effective_fps"] > 0
    encoded = validate_video(output / "annotated_video.mp4", full=True)
    assert encoded["total_frames"] == 4 and encoded["source_fps"] == pytest.approx(5)
    assert encoded["resolution"] == [96, 64]
    assert report["status"] == "completed"


def test_max_frames_and_no_exports(make_video, tmp_path, fake_detector):
    report = process_video(make_video(), tmp_path / "out", Config(stride=2, max_frames=2,
                           save_video=False, save_csv=False, save_json=False), fake_detector)
    assert report["processed_frames"] == 2 and report["decoded_frames"] == 3
    assert report["status"] == "limited"
    assert list((tmp_path / "out").iterdir()) == []


def test_output_not_overwritten(make_video, tmp_path, fake_detector):
    output = tmp_path / "out"
    output.mkdir()
    original = output / "important.txt"
    original.write_text("original")
    with pytest.raises(FileExistsError):
        process_video(make_video(), output, Config(), fake_detector)
    assert original.read_text() == "original"


@pytest.mark.parametrize("exception,status", [(RuntimeError("predict failed"), "failed"),
                                             (KeyboardInterrupt(), "interrupted")])
def test_failure_finalizes_outputs(make_video, tmp_path, fake_detector, monkeypatch, exception, status):
    def fail(*args):
        raise exception
    monkeypatch.setattr(fake_detector, "predict", fail)
    output = tmp_path / "out"
    with pytest.raises(type(exception)):
        process_video(make_video(), output, Config(save_video=False), fake_detector)
    report = json.loads((output / "metrics.json").read_text())
    assert report["status"] == status and report["errors"]
    assert report["processed_frames"] == 0
    assert (output / "detections.csv").read_text().startswith("video,")


def test_json_strict(tmp_path):
    path = tmp_path / "report.json"
    save_json(path, {"unicode": "referee", "fps": 12.3})
    assert json.loads(path.read_text())["unicode"] == "referee"
    assert processing_fps(20, 2) == 10 and processing_fps(0, 0) == 0


def test_batch_continues_and_normalizes(make_video, tmp_path, monkeypatch):
    from src import batch_inference as batch
    for name in ["a.mp4", "b.mp4", "c.mp4"]:
        make_video(name)
    (tmp_path / "broken.mp4").write_bytes(b"broken")
    monkeypatch.setattr(batch, "Detector", FakeDetector)
    monkeypatch.setattr(batch, "select_device", lambda _: ("cpu", []))
    reports = process_batch(tmp_path, tmp_path / "results", Config(save_video=False), min_videos=3)
    assert len(reports) == 4
    assert sum(r["status"] == "completed" for r in reports) == 3
    rows = list(csv.DictReader((tmp_path / "results" / "comparison.csv").open()))
    assert float(rows[0]["per_100_frames_Players"]) == 100
    assert (tmp_path / "results" / "comparison.md").exists()
    assert any(r["status"] == "failed_validation" for r in reports)


def test_batch_continues_prediction_error(make_video, tmp_path, monkeypatch):
    from src import batch_inference as batch
    make_video("a.mp4")
    make_video("b.mp4")
    class FailingOnce(FakeDetector):
        calls = 0
        def predict(self, frame, config):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("first video failure")
            return super().predict(frame, config)
    monkeypatch.setattr(batch, "Detector", FailingOnce)
    monkeypatch.setattr(batch, "select_device", lambda _: ("cpu", []))
    reports = process_batch(tmp_path, tmp_path / "results", Config(save_video=False))
    assert [r["status"] for r in reports] == ["failed", "completed"]


def test_list_only_and_minimum(make_video, tmp_path):
    make_video()
    assert inspect_inputs(tmp_path)[0]["valid"]
    with pytest.raises(ValueError, match="3 valid videos"):
        process_batch(tmp_path, tmp_path / "out", Config(), min_videos=3)
    assert not (tmp_path / "out").exists()


def test_weight_integrity_and_provenance(tmp_path, monkeypatch):
    from src import model
    path = tmp_path / "weights.pt"
    monkeypatch.setattr(model, "WEIGHTS", path)
    with pytest.raises(FileNotFoundError):
        model.verify_weights()
    path.write_bytes(b"test-only-checkpoint")
    manifest = {"repo_id": model.REPO, "filename": model.FILENAME, "size_bytes": path.stat().st_size,
                "sha256": model.sha256(path)}
    path.with_suffix(".json").write_text(json.dumps(manifest))
    assert model.verify_weights() == manifest
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="integrity"):
        model.verify_weights()


def test_official_download_only_one_file(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import huggingface_hub
    from src import model
    original = tmp_path / "cached.pt"
    original.write_bytes(b"official-source-test-only")
    weights = tmp_path / "models" / model.FILENAME
    monkeypatch.setattr(model, "WEIGHTS", weights)
    calls = []
    entry = SimpleNamespace(rfilename=model.FILENAME, size=original.stat().st_size,
                            lfs=SimpleNamespace(sha256=model.sha256(original)))
    class API:
        def model_info(self, repo, **kwargs):
            assert repo == model.REPO and kwargs["revision"] == model.REVISION
            return SimpleNamespace(sha=model.REVISION, siblings=[entry])
    def download(**kwargs):
        calls.append(kwargs)
        return str(original)
    monkeypatch.setattr(huggingface_hub, "HfApi", API)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    manifest = model.download_weights()
    assert weights.read_bytes() == original.read_bytes()
    assert calls == [{"repo_id": model.REPO, "filename": model.FILENAME, "revision": model.REVISION}]
    assert model.download_weights() == manifest and len(calls) == 1


def test_gitkeep_allows_initial_batch_output(tmp_path):
    from src.inference import reserve_output
    output = tmp_path / "results"
    output.mkdir()
    marker = output / ".gitkeep"
    marker.touch()
    reserve_output(output)
    assert marker.exists()


def test_zero_detections_keeps_csv_header(make_video, tmp_path, fake_detector, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(fake_detector, "predict", lambda frame, config: SimpleNamespace(boxes=None))
    output = tmp_path / "out"
    report = process_video(make_video(), output, Config(save_video=False), fake_detector)
    assert report["processed_frames"] == 7 and sum(report["detections_by_class"].values()) == 0
    with (output / "detections.csv").open() as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == COLUMNS and list(reader) == []


def test_nonmonotonic_pts_fallback(make_video, tmp_path, fake_detector, monkeypatch):
    import cv2
    from src import inference
    from src.video_io import open_video
    path = make_video()
    class Capture:
        def __init__(self):
            self.inner = open_video(path)
        def get(self, key):
            return 0 if key == cv2.CAP_PROP_POS_MSEC else self.inner.get(key)
        def read(self):
            return self.inner.read()
        def getBackendName(self):
            return self.inner.getBackendName()
        def release(self):
            self.inner.release()
    monkeypatch.setattr(inference, "open_video", lambda _: Capture())
    output = tmp_path / "out"
    report = process_video(path, output, Config(stride=2, save_video=False), fake_detector)
    rows = list(csv.DictReader((output / "detections.csv").open()))
    assert [float(row["timestamp_seconds"]) for row in rows] == pytest.approx([0, .2, .4, .6])
    assert any("PTS" in warning for warning in report["warnings"])


def test_duplicate_stems_rejected(make_video, tmp_path):
    import shutil
    first = make_video("same.mp4")
    shutil.copyfile(first, tmp_path / "same.mov")
    with pytest.raises(ValueError, match="Duplicate input stems"):
        process_batch(tmp_path, tmp_path / "out", Config())


def test_batch_stops_on_interrupt(make_video, tmp_path, monkeypatch):
    from src import batch_inference as batch
    make_video("a.mp4")
    make_video("b.mp4")
    class Interrupting(FakeDetector):
        def predict(self, frame, config):
            raise KeyboardInterrupt
    monkeypatch.setattr(batch, "Detector", Interrupting)
    monkeypatch.setattr(batch, "select_device", lambda _: ("cpu", []))
    with pytest.raises(KeyboardInterrupt):
        process_batch(tmp_path, tmp_path / "results", Config(save_video=False, save_json=False))
    assert not (tmp_path / "results" / "b").exists()
    report = json.loads((tmp_path / "results" / "run.json").read_text())
    assert report["interrupted"]

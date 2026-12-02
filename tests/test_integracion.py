"""Pruebas reales del checkpoint oficial; ninguna entrada real de hockey."""
import numpy as np
import pytest
from src.configuracion import Config, WEIGHTS
from src.modelo import Detector, EXPECTED_CLASSES, canonical_class, probe_mps, select_device, verify_weights
from src.inferencia import process_video
from src.procesamiento_video import validate_video

pytestmark = pytest.mark.integration


def test_official_weights():
    manifest = verify_weights()
    assert WEIGHTS.stat().st_size > 1_000_000
    assert len(manifest["revision"]) == 40
    assert manifest["sha256"] == manifest["published_sha256"]


def test_real_mps_tensor():
    report = probe_mps()
    if not report["is_available"]:
        pytest.skip("MPS no visible en este contexto; repetir fuera del sandbox.")
    assert report["is_built"] and report["tensor_ok"], report


@pytest.fixture(scope="module")
def official_detector():
    device, _ = select_device("auto")
    return Detector(device)


def test_model_classes_and_synthetic_image(official_detector, request):
    request.node.user_properties.append(("device", official_detector.device))
    assert {canonical_class(name) for name in official_detector.names.values()} == EXPECTED_CLASSES
    assert set(official_detector.names) == set(range(7))
    assert official_detector.names == {0: "centriod", 1: "faceoff", 2: "goal", 3: "goalie",
                                       4: "player", 5: "puck", 6: "referee"}
    assert official_detector.model.model.yaml["depth_multiple"] == pytest.approx(.67)
    assert official_detector.model.model.yaml["width_multiple"] == pytest.approx(.75)
    if probe_mps()["tensor_ok"]:
        assert official_detector.device == "mps"
    result = official_detector.predict(np.zeros((640, 640, 3), dtype=np.uint8), Config())
    assert result.orig_shape == (640, 640)
    assert result.boxes is not None


def test_official_model_synthetic_video(official_detector, make_video, tmp_path, request):
    request.node.user_properties.append(("device", official_detector.device))
    report = process_video(make_video(frames=3), tmp_path / "technical-output",
                           Config(max_frames=2), official_detector)
    assert report["processed_frames"] == 2 and report["status"] == "limited"
    assert report["device"] == official_detector.device
    assert validate_video(tmp_path / "technical-output" / "video_anotado.mp4", True)["total_frames"] == 2

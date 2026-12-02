"""Fixtures temporales sintéticas: nunca se escriben en videos/entrada."""
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
import pytest
import torch
from src import ROOT

(ROOT / ".cache" / "pytest").mkdir(parents=True, exist_ok=True)

NAMES = {0: "Center Ice", 1: "Faceoff Dots", 2: "Goal Frame", 3: "Goaltender",
         4: "Players", 5: "Puck", 6: "Referee"}


@pytest.fixture
def make_video(tmp_path):
    def make(name="synthetic.mp4", frames=7, fps=10.0):
        path = tmp_path / name
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (96, 64))
        assert writer.isOpened(), "El entorno no puede codificar el video sintético."
        try:
            for index in range(frames):
                writer.write(np.full((64, 96, 3), index * 20, dtype=np.uint8))
        finally:
            writer.release()
        return path
    return make


class FakeDetector:
    names = NAMES
    device = "cpu"
    provenance = {"test_only": True}

    def __init__(self, device="cpu"):
        self.device = device

    def warmup(self, config):
        pass

    def predict(self, frame, config):
        boxes = SimpleNamespace(data=torch.tensor([[10., 12., 30., 40., .9, 4.]]))
        def plot(**kwargs):
            image = frame.copy()
            cv2.rectangle(image, (10, 12), (30, 40), (0, 255, 0), 2)
            return image
        return SimpleNamespace(names=self.names, boxes=boxes, plot=plot)


@pytest.fixture
def fake_detector():
    return FakeDetector()

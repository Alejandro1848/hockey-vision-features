import csv
from pathlib import Path
import numpy as np
import pytest
import torch
from ultralytics.engine.results import Results
from src.configuracion import Config
from src.exportacion import discard_invalid_boxes
from src.inferencia import process_video


@pytest.mark.parametrize("invalid", [
    [1., 0., 95., 0., .3, 1.],
    [20., 10., 20., 30., .4, 1.],
    [30., 10., 20., 30., .4, 1.],
    [float('nan'), 10., 20., 30., .4, 1.],
])
def test_reject_invalid_and_keep_valid(invalid):
    frame = np.zeros((64, 96, 3), dtype=np.uint8)
    result = Results(frame, path="test", names={1: "faceoff", 4: "player"},
                     boxes=torch.tensor([invalid, [10., 12., 30., 40., .9, 4.]]))
    assert discard_invalid_boxes(result) == {"faceoff": 1}
    assert len(result.boxes) == 1
    assert result.boxes.cls.tolist() == [4.]


def test_pipeline_uses_same_filtered_boxes_for_video_csv_and_metrics(make_video, tmp_path, fake_detector, monkeypatch):
    plotted = []
    def predict(frame, config):
        result = Results(frame, path="test", names=fake_detector.names,
                         boxes=torch.tensor([[1., 0., 95., 0., .3, 1.], [10., 12., 30., 40., .9, 4.]]))
        def plot(**kwargs):
            plotted.append(len(result.boxes))
            return frame
        result.plot = plot
        return result
    monkeypatch.setattr(fake_detector, "predict", predict)
    output = tmp_path / "filtered"
    report = process_video(make_video(), output, Config(), fake_detector)
    assert report["discarded_invalid_boxes"] == 7
    assert report["discarded_invalid_boxes_by_class"] == {"Faceoff Dots": 7}
    assert report["detections_by_class"]["Faceoff Dots"] == 0
    assert report["detections_by_class"]["Players"] == 7
    assert plotted == [1] * 7
    with (output / "detecciones.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 7 and all(row["class_name"] == "Players" for row in rows)

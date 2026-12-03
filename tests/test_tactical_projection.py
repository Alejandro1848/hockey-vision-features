"""Test rink geometry, saved calibrations and tracking."""
import math

import numpy as np
import pytest

from src import ROOT
from src.rink_calibration import LANDMARK_LABELS, calibrate_frame, load_calibration
from src.homography import distance_m, propagate, estimate_homography, image_to_rink, project, check_distribution
from src.rink import FOOT_IN_METERS, load_rink
import pandas as pd

from src.tactical_projection import PUCK_TRACK_ID, synthetic_camera, project_puck, synthetic_check
from src.tracking import track_skaters

RINK = load_rink()


def test_three_four_five_distance():
    assert distance_m(0, 0, 3, 4) == pytest.approx(5.0)
    assert distance_m(1.5, -2.0, 4.5, 2.0) == pytest.approx(5.0)


def test_complete_synthetic_check():
    r = synthetic_check(RINK)
    assert r["passed"], r
    assert r["distance_3_4_m"] == pytest.approx(5.0, abs=1e-6)
    assert r["scale_1m_m"] == pytest.approx(1.0, abs=1e-6)


def test_image_to_rink_direction():
    G = synthetic_camera()
    m = RINK.landmarks()
    names = ["neutral_spot_left_far", "neutral_spot_right_far", "neutral_spot_left_near", "neutral_spot_right_near"]
    world = np.array([m[n] for n in names])
    H = estimate_homography(project(G, world), world)["H"]
    # The center of the rink should map back to (0, 0) meters.
    assert np.allclose(image_to_rink(H, project(G, [[0, 0]])), [[0, 0]], atol=1e-6)


def test_ransac_threshold_in_meters():
    G = synthetic_camera()
    m = RINK.landmarks()
    names = ["neutral_spot_left_far", "neutral_spot_right_far", "neutral_spot_left_near", "neutral_spot_right_near",
               "center_line_boards_far", "zone_spot_right_far", "zone_spot_left_near", "blue_line_right_boards_far"]
    world = np.array([m[n] for n in names])
    img = project(G, world)
    distant = world.copy(); distant[2] += [1.0, 1.0]     # 1.41 m > 0.5 m → outlier
    assert not estimate_homography(img, distant, 0.5)["inliers"][2]
    nearby = world.copy(); nearby[2] += [0.2, 0.0]     # 0.2 m falls below the loose 2 m inlier threshold.
    assert estimate_homography(img, nearby, 2.0)["inliers"].all()


def test_degenerate_configuration():
    with pytest.raises(ValueError):
        check_distribution([[0, 0], [5, 0], [10, 0], [15, 0]])
    with pytest.raises(ValueError):
        check_distribution([[0, 0], [1, 0], [0, 1]])


def test_synthetic_pan_propagation():
    H = np.eye(3)
    T = np.array([[1, 0, -20.0], [0, 1, 0], [0, 0, 1]])  # Translate the image 20 pixels per frame.
    camera_motion = {t: np.linalg.inv(T) for t in range(1, 6)}
    Ht = propagate(H, camera_motion, 0, 5)
    assert np.allclose(project(Ht, [[0, 0]]), [[100, 0]])
    assert np.allclose(propagate(Ht, camera_motion, 5, 0), H)


def test_rink_dimensions():
    assert RINK.length == pytest.approx(200 * FOOT_IN_METERS)
    assert RINK.width == pytest.approx(85 * FOOT_IN_METERS)
    m = RINK.landmarks()
    assert m["zone_spot_right_far"] == pytest.approx((69 * FOOT_IN_METERS, 22 * FOOT_IN_METERS))
    assert RINK.landmark_status("blue_line_left_boards_far") == "assumed"
    assert RINK.landmark_status("zone_spot_right_near") == "verified"


def test_landmark_labels_and_guide_indices():
    names = list(LANDMARK_LABELS)
    assert set(LANDMARK_LABELS) == set(RINK.landmarks())
    assert len(set(LANDMARK_LABELS.values())) == len(names)
    for number, label in {
        4: "Right blue line at far boards",
        8: "Near edge of center circle",
        19: "Center line at far boards",
        29: "Far right neutral-zone faceoff spot",
    }.items():
        assert LANDMARK_LABELS[names[number - 1]] == label


def test_saved_calibration_held_out_errors_under_one_meter():
    cal = load_calibration(ROOT / "calibrations" / "videoplayback_0_15s.json")
    for kf in cal["keyframes"]:
        if kf["role"] != "calibration":
            continue
        r = calibrate_frame(kf, RINK, cal["ransac_threshold_m"])
        assert r["rmse_inliers_m"] < 0.2, (kf["frame_id"], r["rmse_inliers_m"])
        assert all(e["error_m"] < 1.0 for e in r["held_out"]), (kf["frame_id"], r["held_out"])


def test_track_ids_and_shot_cut():
    frames = list(range(10))
    T = np.array([[1, 0, 15.0], [0, 1, 0], [0, 0, 1]])  # Pan the scene 15 pixels per frame.
    camera_motion = {t: np.linalg.inv(T) for t in frames[1:]}
    dets = {}
    for t in frames:
        dets[t] = [{"object_class": "player", "conf": 0.9, "box": [100 + 15 * t, 200, 140 + 15 * t, 300]},
                   {"object_class": "goalie", "conf": 0.9, "box": [600 + 15 * t, 220, 660 + 15 * t, 320]}]
    rows, roles = track_skaters(frames, dets, camera_motion, cuts=set())
    ids = {f["track_id"] for f in rows}
    assert len(ids) == 2
    assert sorted(roles.values()) == ["goalie", "player"]
    other_rows, _ = track_skaters(frames, dets, camera_motion, cuts={5})
    assert len({f["track_id"] for f in other_rows}) == 4  # A shot cut resets track IDs.


def test_one_puck_per_frame_at_box_center():
    G = synthetic_camera()
    m = RINK.landmarks()
    names = ["neutral_spot_left_far", "neutral_spot_right_far", "neutral_spot_left_near", "neutral_spot_right_near"]
    world = np.array([m[n] for n in names])
    H = estimate_homography(project(G, world), world)["H"]
    u, v = project(G, [[3.0, -2.0]])[0]          # The puck is at (3, 2) m with negative y.
    det = pd.DataFrame([
        {"frame_id": 0, "class_name": "puck", "confidence": 0.6, "x1": u - 12, "y1": v - 10, "x2": u + 12, "y2": v + 10},
        {"frame_id": 0, "class_name": "puck", "confidence": 0.3, "x1": 10, "y1": 10, "x2": 30, "y2": 30},   # Duplicate detection.
        {"frame_id": 1, "class_name": "puck", "confidence": 0.5, "x1": u - 12, "y1": v - 10, "x2": u + 12, "y2": v + 10},
        {"frame_id": 1, "class_name": "player", "confidence": 0.9, "x1": 0, "y1": 0, "x2": 50, "y2": 120},
    ])
    cal = pd.DataFrame({"calibration_valid": [1, 0]}, index=[0, 1])
    puck, discarded = project_puck(det, {0: H, 1: H}, cal, RINK, pd.Series([0.0, 1 / 60], index=[0, 1]))
    assert discarded == 1
    assert list(puck.frame_id) == [0, 1] and (puck.track_id == PUCK_TRACK_ID).all()
    assert puck.loc[0, "confidence"] == pytest.approx(0.6)
    assert (puck.loc[0, "x_m"], puck.loc[0, "y_m"]) == (pytest.approx(3.0, abs=1e-6), pytest.approx(-2.0, abs=1e-6))
    assert puck.loc[1, "calibration_valid"] == 0 and np.isnan(puck.loc[1, "x_m"])   # Position is unknown without a valid calibration.

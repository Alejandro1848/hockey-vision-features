"""Project saved detections onto the rink, track skaters and measure their separation. Skaters use the bottom center of the box. The puck uses the highest-confidence detection in each frame and track ID -1. Use --reuse to evaluate another pair from a previous run."""
if __package__ in {None, ""}:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import math
import shlex
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src import ROOT
from src.legacy_data import input_file, read_table, translate_record
from src.rink_calibration import calibrate_frame, draw_template, load_calibration, project_path, video_path
from src.homography import (distance_m, propagate, held_out_error, estimate_homography, image_to_rink,
                            background_mask, ice_mask, camera_motion, project, alignment_score)
from src.rink import Rink, load_rink
from src.tracking import track_skaters

BOX_CLASSES = ("player", "goalie", "referee", "puck")
COL_A, COL_B = (0, 140, 255), (255, 200, 0)   # BGR colors for skaters A and B.
COL_PUCK = (255, 0, 255)                         # Magenta in BGR.


# --------------------------------------------------------------------------------------------
# Synthetic checks with known geometry.
# --------------------------------------------------------------------------------------------

def synthetic_camera() -> np.ndarray:
    """Simulated elevated broadcast camera, mapping rink coordinates to image pixels."""
    K = np.array([[1500.0, 0, 960], [0, 1500.0, 540], [0, 0, 1]])
    C = np.array([0.0, -32.0, 16.0])
    target = np.array([6.0, 0.0, 0.0])
    z = (target - C) / np.linalg.norm(target - C)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])
    t = -R @ C
    return K @ np.column_stack([R[:, 0], R[:, 1], t])


def synthetic_check(rink: Rink) -> dict:
    G = synthetic_camera()                         # Ground-truth rink-to-image mapping.
    m = rink.landmarks()
    names = ["neutral_spot_left_far", "neutral_spot_right_far", "neutral_spot_left_near",
               "neutral_spot_right_near", "center_line_boards_far", "zone_spot_right_far",
               "zone_spot_left_near", "blue_line_right_boards_far"]
    world = np.array([m[n] for n in names])
    img = project(G, world)
    r = {}
    est = estimate_homography(img, world, 0.5)
    H = est["H"]
    a, b = np.array([1.0, 2.0]), np.array([4.0, 6.0])  # Three meters apart along x and four along y.
    ia, ib = project(G, [a, b])
    pa, pb = project(H, [ia, ib])
    r["recovered_point_A_m"] = pa.round(6).tolist()
    r["recovered_point_B_m"] = pb.round(6).tolist()
    r["distance_3_4_m"] = round(distance_m(*pa, *pb), 6)
    r["max_landmark_error_m"] = float(est["residuals_m"].max())
    # Recover rink meters using the image-to-rink direction.
    wrong_inverse = project(np.linalg.inv(H), [ia])[0]
    r["correct_direction"] = bool(np.allclose(pa, a, atol=1e-6) and not np.allclose(wrong_inverse, a, atol=1.0))
    # A one-meter segment must survive a round trip through the image.
    i0, i1 = project(G, [[0, 0], [1, 0]])
    p0, p1 = project(H, [i0, i1])
    r["scale_1m_m"] = round(float(np.linalg.norm(p1 - p0)), 6)
    # A two-meter displacement along both axes must exceed the 0.5 m RANSAC threshold.
    displaced = world.copy(); displaced[2] += [2.0, 2.0]
    est2 = estimate_homography(img, displaced, 0.5)
    r["ransac_detects_outlier"] = bool(not est2["inliers"][2] and est2["inliers"].sum() == len(world) - 1)
    r["ransac_rmse_inliers_m"] = float(est2["rmse_inliers_m"])
    # Evaluate a held-out point after adding one pixel of Gaussian noise to fitting points.
    rng = np.random.default_rng(0)
    est3 = estimate_homography(img[:7] + rng.normal(0, 1.0, (7, 2)), world[:7], 0.5)
    x8, y8 = world[7]
    r["held_out_error_1px_noise_m"] = round(held_out_error(est3["H"], {"u": img[7, 0], "v": img[7, 1], "x_m": x8, "y_m": y8}), 4)
    # Simulate ten frames of camera motion with a pan and a 1.02 zoom factor.
    S = np.array([[1.02, 0, -25.0], [0, 1.02, -8.0], [0, 0, 1]])  # Previous frame to current frame.
    camera_transforms = {t: np.linalg.inv(S) for t in range(1, 11)}            # t → t-1
    Gt = np.linalg.matrix_power(S, 10) @ G
    Ht = propagate(H, camera_transforms, 0, 10)
    q = project(Gt, [a])
    r["propagation_error_m"] = float(np.linalg.norm(project(Ht, q)[0] - a))
    # Reject four collinear fitting points.
    try:
        estimate_homography(img[:4], np.array([[0, 0], [1, 0], [2, 0], [3, 0.0]]))
        r["rejects_collinear_points"] = False
    except ValueError:
        r["rejects_collinear_points"] = True
    r["passed"] = bool(abs(r["distance_3_4_m"] - 5) < 1e-6 and r["correct_direction"] and abs(r["scale_1m_m"] - 1) < 1e-6
                         and r["ransac_detects_outlier"] and r["propagation_error_m"] < 1e-6 and r["rejects_collinear_points"])
    return r


# --------------------------------------------------------------------------------------------
# Video projection pipeline.
# --------------------------------------------------------------------------------------------

def read_clip(video: Path, f0: int, f1: int):
    """Yield frame indices and images for the half-open interval [first, last)."""
    cap = cv2.VideoCapture(str(video))
    try:
        i = 0
        while i < f1:
            ok, img = cap.read()
            if not ok:
                break
            if i >= f0:
                yield i, img
            i += 1
    finally:
        cap.release()


def boxes_at_frame(det: pd.DataFrame, t: int, classes=BOX_CLASSES) -> list:
    d = det[(det.frame_id == t) & det.class_name.isin(classes)]
    return d[["x1", "y1", "x2", "y2"]].to_numpy().tolist()


PUCK_TRACK_ID = -1   # Reserve this ID for the single puck observation in each frame.


def puck_per_frame(det: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Return the highest-confidence puck detection per frame and the discarded count."""
    p = det[det.class_name == "puck"]
    best = p.sort_values(["frame_id", "confidence"], ascending=[True, False]).drop_duplicates("frame_id")
    return best, len(p) - len(best)


def project_puck(det: pd.DataFrame, Hs: dict, cal_df: pd.DataFrame, rink: Rink, ts: pd.Series) -> tuple[pd.DataFrame, int]:
    """Export puck observations using the trajectory schema. Project the box center on the assumption that the puck is on the ice. Airborne pucks violate this assumption."""
    best, discarded = puck_per_frame(det)
    cols = ["timestamp_s", "frame_id", "track_id", "role", "object_class", "confidence", "u_px", "v_px", "x_m", "y_m",
            "calibration_valid", "inside_rink", "x1", "y1", "x2", "y2"]
    rows = []
    for r in best.itertuples():
        tt = int(r.frame_id)
        u, v = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2
        x = y = float("nan")
        valid = int(tt in Hs and tt in cal_df.index and cal_df.at[tt, "calibration_valid"] == 1)
        if valid:
            x, y = image_to_rink(Hs[tt], [[u, v]])[0]
        inside = int(valid and bool(np.isfinite(x)) and rink.contains(x, y, 1.0))
        rows.append({"timestamp_s": ts.get(tt, float("nan")), "frame_id": tt, "track_id": PUCK_TRACK_ID, "role": "puck",
                      "object_class": "puck", "confidence": float(r.confidence), "u_px": u, "v_px": v, "x_m": x, "y_m": y,
                      "calibration_valid": valid, "inside_rink": inside, "x1": r.x1, "y1": r.y1, "x2": r.x2, "y2": r.y2})
    return pd.DataFrame(rows, columns=cols), discarded


def intervals(series: pd.Series, ts: pd.Series) -> list[dict]:
    """Find contiguous runs with the same categorical value."""
    out, start_index, prev = [], None, None
    for i, v in enumerate(series.tolist() + [None]):
        if v != prev:
            if prev is not None:
                out.append({"value": prev, "start_frame": int(series.index[start_index]), "end_frame": int(series.index[i - 1]),
                            "start_s": round(float(ts.iloc[start_index]), 3), "end_s": round(float(ts.iloc[i - 1]), 3),
                            "frames": i - start_index})
            start_index, prev = i, v
    return out


def estimate_camera_path(video, f0, f1, det, zones, min_inliers, min_ratio, use_ice=True):
    camera_transforms, stats = {}, []
    prev = None
    for t, img in read_clip(video, f0, f1):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        m = background_mask(img.shape, boxes_at_frame(det, t), zones)
        ice = ice_mask(img) if use_ice else None
        if ice is not None:
            m = cv2.bitwise_and(m, ice)
        if prev is not None:
            r = camera_motion(prev[0], gray, prev[1])
            cut = r["M"] is None or r["inliers"] < min_inliers or r["ratio"] < min_ratio
            camera_transforms[t] = None if cut else r["M"]
            displacement = float("nan")
            if r["M"] is not None:
                c = np.array([[960, 700], [300, 900], [1600, 900]], float)
                displacement = float(np.mean(np.linalg.norm(project(r["M"], c) - c, axis=1)))
            stats.append({"frame_id": t, "camera_inliers": r["inliers"], "camera_inlier_ratio": round(r["ratio"], 3),
                          "camera_residual_px": round(r["residual_px"], 3), "camera_displacement_px": round(displacement, 2),
                          "cut": bool(cut)})
        else:
            stats.append({"frame_id": t, "camera_inliers": 0, "camera_inlier_ratio": float("nan"), "camera_residual_px": float("nan"),
                          "camera_displacement_px": float("nan"), "cut": True})
        prev = (gray, m)
    return camera_transforms, pd.DataFrame(stats).set_index("frame_id")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="Directory containing detections.csv and metrics.json")
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--video", help="Defaults to the video in the calibration")
    ap.add_argument("--start-s", type=float, default=0.0)
    ap.add_argument("--end-s", type=float, default=15.0)
    ap.add_argument("--ids", type=int, nargs=2, metavar=("A", "B"), help="track IDs for skaters A and B")
    ap.add_argument("--output", help="New output directory")
    ap.add_argument("--reuse", help="Reuse camera motion, calibration and trajectories from a previous output directory")
    ap.add_argument("--alignment-threshold", type=float, default=0.5,
                    help="Minimum alignment score as a fraction of the source keyframe score")
    ap.add_argument("--min-camera-inliers", type=int, default=40)
    ap.add_argument("--min-camera-ratio", type=float, default=0.30)
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args(argv)
    start_time = time.perf_counter()
    timings = {}

    res_dir = project_path(a.results)
    calib = load_calibration(project_path(a.calibration))
    rink = load_rink(project_path(calib.get("rink", "config/nhl_rink.json")))
    video = video_path(a.video or calib["video"])
    meta = json.loads(input_file(res_dir, "metrics.json").read_text())
    fps = float(meta["source_fps"])
    W, Hh = meta["resolution"]
    f0, f1 = int(math.ceil(a.start_s * fps - 1e-9)), int(math.ceil(a.end_s * fps - 1e-9))
    label = f"{a.start_s:g}-{a.end_s:g}s"
    output = project_path(a.output) if a.output else res_dir / (f"tactical_{label}" + (f"_ids{a.ids[0]}_{a.ids[1]}" if a.ids else ""))
    output.mkdir(parents=True, exist_ok=False)  # Require a new output directory.
    command = "cd " + shlex.quote(str(ROOT)) + " && .venv/bin/python -m src.tactical_projection " + " ".join(shlex.quote(x) for x in sys.argv[1:])
    (output / "command.txt").write_text(command + "\n", encoding="utf-8")
    shutil.copyfile(project_path(a.calibration), output / "calibration_used.json")

    t = time.perf_counter()
    det = pd.read_csv(input_file(res_dir, "detections.csv"))
    det = det[(det.frame_id >= f0) & (det.frame_id < f1)].copy()
    ts_frame = det.groupby("frame_id")["timestamp_seconds"].first()
    frames = list(range(f0, f1))
    ts = pd.Series([float(ts_frame.get(i, i / fps)) for i in frames], index=frames)
    timings["detection_read_s"] = time.perf_counter() - t

    synthetic = synthetic_check(rink)
    keyframes = [k for k in calib["keyframes"] if f0 <= k["frame_id"] < f1]
    calibs = {k["frame_id"]: calibrate_frame(k, rink, calib.get("ransac_threshold_m", 0.5))
              for k in keyframes if k.get("role", "calibration") == "calibration"}

    if a.reuse:
        prev_dir = project_path(a.reuse)
        cal_df = read_table(prev_dir, "frame_calibration.csv").set_index("frame_id")
        trajectories = read_table(prev_dir, "trajectories.csv")
        Hs = {int(i): r[[f"h{j}" for j in range(9)]].to_numpy(float).reshape(3, 3)
              for i, r in cal_df.iterrows() if not np.isnan(r["h0"])}
        validation = translate_record(json.loads(input_file(prev_dir, "report.json").read_text()))["calibration"]
        timings["reused_from"] = str(prev_dir)
    else:
        # Estimate inter-frame camera motion and find shot cuts.
        t = time.perf_counter()
        camera_transforms, cam = estimate_camera_path(video, f0, f1, det, calib.get("excluded_regions_px", []),
                                    a.min_camera_inliers, a.min_camera_ratio)
        timings["camera_motion_s"] = time.perf_counter() - t
        cuts = set(cam.index[cam.cut])
        shot = cam.cut.cumsum()
        # Propagate from adjacent calibration keyframes in the same shot.
        candidates = {}
        for tt in frames:
            ks = sorted(k for k in calibs if shot[k] == shot[tt])
            earlier = [k for k in ks if k <= tt]
            later = [k for k in ks if k >= tt]
            selected_keys = sorted({*(earlier[-1:]), *(later[:1])})
            if selected_keys:
                candidates[tt] = {k: propagate(calibs[k]["H"], camera_transforms, k, tt) for k in selected_keys}
        # Choose the candidate whose projected rink lines
        # best match the painted ice markings.
        t = time.perf_counter()
        Hs, origin, alignment, candidate_scores = {}, {}, {}, {}
        rink_lines = rink.polylines()
        for tt, img in read_clip(video, f0, f1):
            if tt in candidates:
                boxes = boxes_at_frame(det, tt)
                sc = {k: alignment_score(img, H, rink_lines, boxes)["score"] for k, H in candidates[tt].items()}
                k = max(sc, key=lambda k: -1 if np.isnan(sc[k]) else sc[k])
                Hs[tt], origin[tt], alignment[tt] = candidates[tt][k], k, sc[k]
                candidate_scores[tt] = sc
        timings["alignment_s"] = time.perf_counter() - t
        rows = []
        for tt in frames:
            reason = ""
            if tt not in Hs:
                reason = "missing_shot_keyframe"
            else:
                ref = alignment.get(origin[tt], float("nan"))
                if not (alignment.get(tt, 0) >= a.alignment_threshold * ref):
                    reason = "low_alignment"
            H = Hs.get(tt, np.full((3, 3), np.nan))
            rows.append({"frame_id": tt, "timestamp_s": ts[tt], "shot": int(shot[tt]), "cut": bool(cam.at[tt, "cut"]),
                          "keyframe": origin.get(tt, ""), "frames_from_keyframe": (tt - origin[tt]) if tt in origin else "",
                          "calibration_valid": int(reason == ""), "reason": reason,
                          "alignment": round(alignment.get(tt, float("nan")), 4),
                          "alignment_candidates": json.dumps({str(k): round(v, 3) for k, v in candidate_scores.get(tt, {}).items()}),
                          **{c: cam.at[tt, c] for c in ("camera_inliers", "camera_inlier_ratio", "camera_residual_px", "camera_displacement_px")},
                          **{f"h{j}": H.ravel()[j] for j in range(9)}})
        cal_df = pd.DataFrame(rows).set_index("frame_id")
        cal_df.to_csv(output / "frame_calibration.csv")
        # Validate held-out keyframes and quantify drift between calibration keyframes.
        validation = {"keyframes": [], "keyframe_drift": []}
        landmarks = rink.landmarks()
        for k, c in calibs.items():
            validation["keyframes"].append({
                "frame_id": k, "role": "calibration", "method": c["method"], "fit_rmse_m": round(c["rmse_inliers_m"], 4),
                "distribution": c["distribution"], "fit": c["fit"], "held_out": c["held_out"],
                "alignment": round(alignment.get(k, float("nan")), 4)})
        for kf in keyframes:
            k = kf["frame_id"]
            if kf.get("role") == "validation":
                errs = []
                for p in kf["points"]:
                    if k in Hs:
                        x, y = landmarks[p["landmark"]]
                        errs.append({"name": p["landmark"], "kind": "point", "landmark_status": rink.landmark_status(p["landmark"]),
                                     "error_m": held_out_error(Hs[k], {"u": p["u"], "v": p["v"], "x_m": x, "y_m": y})})
                for rr in kf.get("references", []):
                    if k in Hs:
                        errs.append({"name": rr.get("note", rr["kind"]), "kind": rr["kind"], "landmark_status": rr.get("state", "verified"),
                                     "error_m": held_out_error(Hs[k], rr)})
                validation["keyframes"].append({
                    "frame_id": k, "role": "validation", "propagated_from": origin.get(k), "frames_from_keyframe": (k - origin[k]) if k in origin else None,
                    "calibration_valid": int(cal_df.at[k, "calibration_valid"]), "held_out": errs,
                    "alignment": round(alignment.get(k, float("nan")), 4)})
        # Propagate between consecutive calibration keyframes in the same shot
        # and compare with the second frame's landmarks to measure drift and extrapolation.
        order = sorted(calibs)
        pairs = [(a_, b_) for a_, b_ in zip(order[:-1], order[1:]) if shot[a_] == shot[b_]]
        keyframes_by_id = {kf["frame_id"]: kf for kf in keyframes}
        for k1, k2 in pairs + [(b_, a_) for a_, b_ in pairs]:
            Hp = propagate(calibs[k1]["H"], camera_transforms, k1, k2)
            e = [held_out_error(Hp, {"u": p["u"], "v": p["v"], "x_m": landmarks[p["landmark"]][0], "y_m": landmarks[p["landmark"]][1]})
                 for p in keyframes_by_id[k2]["points"]]
            validation["keyframe_drift"].append({"start": k1, "end": k2, "frames": k2 - k1,
                                                      "mean_error_m": round(float(np.mean(e)), 3),
                                                      "error_max_m": round(float(np.max(e)), 3)})
        # Track skaters and project their positions.
        t = time.perf_counter()
        dets = {}
        for r in det[det.class_name.isin(["player", "goalie", "referee"])].itertuples():
            dets.setdefault(int(r.frame_id), []).append({"object_class": r.class_name, "conf": float(r.confidence),
                                                         "box": [r.x1, r.y1, r.x2, r.y2]})
        obs, roles = track_skaters(frames, dets, camera_transforms, cuts)
        trajectories = pd.DataFrame(obs)
        trajectories["role"] = trajectories.track_id.map(roles)
        trajectories["u_px"] = (trajectories.x1 + trajectories.x2) / 2   # Approximate ice contact with the bottom center of the box.
        trajectories["v_px"] = trajectories.y2
        xy = np.full((len(trajectories), 2), np.nan)
        valid = np.zeros(len(trajectories), int)
        for tt, idx in trajectories.groupby("frame_id").groups.items():
            if tt in Hs and cal_df.at[tt, "calibration_valid"] == 1:
                xy[trajectories.index.get_indexer(idx)] = image_to_rink(Hs[tt], trajectories.loc[idx, ["u_px", "v_px"]].to_numpy())
                valid[trajectories.index.get_indexer(idx)] = 1
        trajectories["x_m"], trajectories["y_m"] = xy[:, 0], xy[:, 1]
        trajectories["calibration_valid"] = valid
        trajectories["inside_rink"] = [int(v == 1 and np.isfinite(x) and rink.contains(x, y, 1.0)) for x, y, v in zip(trajectories.x_m, trajectories.y_m, valid)]
        trajectories["timestamp_s"] = trajectories.frame_id.map(ts)
        trajectories = trajectories.rename(columns={"conf": "confidence"})
        trajectories = trajectories[["timestamp_s", "frame_id", "track_id", "role", "object_class", "confidence", "u_px", "v_px", "x_m", "y_m",
                     "calibration_valid", "inside_rink", "x1", "y1", "x2", "y2"]].sort_values(["frame_id", "track_id"])
        timings["tracking_projection_s"] = time.perf_counter() - t

    # Add one puck detection per frame, including when reusing trajectories from an older run.
    t = time.perf_counter()
    if not (trajectories.object_class == "puck").any():
        puck, discarded_pucks = project_puck(det, Hs, cal_df, rink, ts)
        trajectories = pd.concat([trajectories, puck], ignore_index=True).sort_values(["frame_id", "track_id"])
    else:
        discarded_pucks = None  # Puck observations were already in the reused trajectories.
    trajectories.to_csv(output / "trajectories.csv", index=False, float_format="%.4f")
    timings["puck_s"] = time.perf_counter() - t
    puck = trajectories[trajectories.object_class == "puck"]

    # Summarize skater tracks and choose two IDs for distance measurements.
    skaters = trajectories[trajectories.object_class != "puck"]
    valid_tracks = skaters[(skaters.calibration_valid == 1) & (skaters.inside_rink == 1)]
    summary = skaters.groupby("track_id").agg(role=("role", "first"), first_frame=("frame_id", "min"), last_frame=("frame_id", "max"),
                                           observed_frames=("frame_id", "nunique"), mean_confidence=("confidence", "mean"))
    summary["frames_with_valid_position"] = valid_tracks.groupby("track_id").frame_id.nunique().reindex(summary.index).fillna(0).astype(int)
    summary["clip_coverage_pct"] = (100 * summary.observed_frames / len(frames)).round(2)
    summary["valid_coverage_pct"] = (100 * summary.frames_with_valid_position / len(frames)).round(2)
    summary.to_csv(output / "track_summary.csv", float_format="%.4f")
    if a.ids:
        id_a, id_b = a.ids
        for i in (id_a, id_b):
            if i not in summary.index:
                raise SystemExit(f"Track ID {i} does not exist in this clip. See {output / 'track_summary.csv'}.")
        selection = "explicit --ids"
    else:
        fr = valid_tracks.groupby("track_id").frame_id.apply(set)
        goalies = [i for i in fr.index if summary.at[i, "role"] == "goalie"]
        players = [i for i in fr.index if summary.at[i, "role"] == "player"]
        if goalies:
            id_b = max(goalies, key=lambda i: len(fr[i]))
            id_a = max(players, key=lambda i: len(fr[i] & fr[id_b]))
            selection = "automatic: goalie with the most valid frames (B) and player with the most simultaneous frames (A)"
        else:
            pairs = [(len(fr[i] & fr[j]), i, j) for i in players for j in players if i < j]
            _, id_a, id_b = max(pairs)
            selection = "automatic: two players with the most simultaneous valid observations"

    # Compute the A-B distance over time.
    pos = valid_tracks.set_index(["frame_id", "track_id"])[["x_m", "y_m"]]
    rows = []
    for tt in frames:
        cv_ = int(cal_df.at[tt, "calibration_valid"])
        pa = pos.loc[(tt, id_a)].to_numpy() if (tt, id_a) in pos.index else None
        pb = pos.loc[(tt, id_b)].to_numpy() if (tt, id_b) in pos.index else None
        if not cv_:
            state = "uncalibrated"
        elif pa is None and pb is None:
            state = "missing_A_and_B"
        elif pa is None:
            state = "missing_A"
        elif pb is None:
            state = "missing_B"
        else:
            state = "ok"
        d = distance_m(pa[0], pa[1], pb[0], pb[1]) if state == "ok" else float("nan")
        rows.append({"timestamp_s": ts[tt], "frame_id": tt, "id_A": id_a, "id_B": id_b,
                      "x_A_m": pa[0] if pa is not None and cv_ else np.nan, "y_A_m": pa[1] if pa is not None and cv_ else np.nan,
                      "x_B_m": pb[0] if pb is not None and cv_ else np.nan, "y_B_m": pb[1] if pb is not None and cv_ else np.nan,
                      "distance_m": d, "state": state})
    dist = pd.DataFrame(rows)
    dist.to_csv(output / "distance_A_B.csv", index=False, float_format="%.4f")
    valid_pct = 100 * dist.distance_m.notna().mean()
    plot_distance(dist, cal_df, ts, id_a, id_b, summary, valid_pct, output / "distance_A_B.png")

    # Render synchronized video.
    if not a.no_video:
        t = time.perf_counter()
        render(video, f0, f1, fps, ts, trajectories, cal_df, Hs, rink, id_a, id_b, summary, dist, output / "tactical.mp4")
        timings["video_s"] = time.perf_counter() - t

    timings["total_s"] = time.perf_counter() - start_time
    uncalibrated = [x for x in intervals(cal_df.reason.replace("", "valid"), ts) if x["value"] != "valid"]
    report = {
        "video": str(video), "clip": {"start_s": a.start_s, "end_s": a.end_s, "first_frame": f0, "last_frame": f1 - 1,
                                       "frames": len(frames), "fps": fps},
        "detections": str(input_file(res_dir, "detections.csv")), "box_coordinates": "original video pixels (Ultralytics reverses letterboxing with scale_boxes)",
        "synthetic_check": synthetic,
        "calibration": validation,
        "shots": intervals(cal_df.shot, ts),
        "uncalibrated_intervals": uncalibrated,
        "valid_calibration_pct": round(100 * cal_df.calibration_valid.mean(), 2),
        "ids": {"A": id_a, "B": id_b, "role_A": summary.at[id_a, "role"], "role_B": summary.at[id_b, "role"], "selection": selection},
        "coverage": {str(i): {k: (float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v)
                               for k, v in summary.loc[i].items()} for i in (id_a, id_b)},
        "distance": {"clip_with_data_pct": round(valid_pct, 2),
                      "statuses": dist.state.value_counts().to_dict(),
                      "min_m": round(float(dist.distance_m.min()), 3) if dist.distance_m.notna().any() else None,
                      "max_m": round(float(dist.distance_m.max()), 3) if dist.distance_m.notna().any() else None,
                      "mean_m": round(float(dist.distance_m.mean()), 3) if dist.distance_m.notna().any() else None},
        "puck": {"criterion": "project the center of the highest-confidence puck box in each frame assuming the puck is on the ice",
                 "track_id": PUCK_TRACK_ID,
                 "frames_with_detection": int(len(puck)),
                 "frames_with_2d_position": int(((puck.calibration_valid == 1) & (puck.inside_rink == 1)).sum()),
                 "clip_with_2d_position_pct": round(100 * float(((puck.calibration_valid == 1) & (puck.inside_rink == 1)).sum()) / len(frames), 2),
                 "discarded_duplicate_detections": discarded_pucks},
        "timings": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in timings.items()},
        "command": command,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("ids", "distance", "puck", "valid_calibration_pct", "timings")}, indent=2, ensure_ascii=False, default=str))
    print(f"Results in {output}")
    return 0


# --------------------------------------------------------------------------------------------
# Distance plot and tactical video.
# --------------------------------------------------------------------------------------------

def plot_distance(dist, cal_df, ts, id_a, id_b, summary, pct, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=130)
    t = dist.timestamp_s.to_numpy()
    inval = cal_df.calibration_valid.reindex(dist.frame_id).to_numpy() == 0
    missing = dist.state.isin(["missing_A", "missing_B", "missing_A_and_B"]).to_numpy()
    dt = 1 / 59.94
    for mask, color, lab in ((inval, "#d9d9d9", "invalid calibration"), (missing & ~inval, "#fde2c4", "missing A or B")):
        first_item = True
        for x in t[mask]:
            ax.axvspan(x - dt / 2, x + dt / 2, color=color, lw=0, label=lab if first_item else None)
            first_item = False
    ax.plot(t, dist.distance_m, color="#1f4e79", lw=1.6, label="A-B distance")
    ax.set_xlabel("clip time (s)")
    ax.set_ylabel("distance (m)")
    ax.set_xlim(t.min(), t.max())
    ax.grid(alpha=0.3)
    ax.set_title(f"Distance between player A (ID {id_a}, {summary.at[id_a, 'role']}) and player B (ID {id_b}, {summary.at[id_b, 'role']}) — "
                 f"{pct:.1f}% of clip with measurements", fontsize=10)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


class RinkPanel:
    def __init__(self, rink: Rink, width=1280, height=580, header_height=34, footer_height=28):
        self.p, self.W, self.H, self.header_height = rink, width, height, header_height
        self.s = min((width - 60) / rink.length, (height - header_height - footer_height - 16) / rink.width)  # Use the same scale on both axes.
        self.cx, self.cy = width / 2, header_height + 8 + (height - header_height - footer_height - 16) / 2
        base = np.full((height, width, 3), 235, np.uint8)
        for color, pl in rink.polylines(step=0.25):
            col = {"red": (60, 60, 210), "blue": (200, 120, 40), "area": (60, 60, 210), "boards": (40, 40, 40)}[color]
            cv2.polylines(base, [self.px(pl)], color == "boards", col, 3 if color in ("blue", "boards") else 2, cv2.LINE_AA)
        ice = np.zeros((height, width), np.uint8)
        cv2.fillPoly(ice, [self.px(rink.polylines()[0][1])], 255)
        base[ice > 0] = np.maximum(base[ice > 0], 250)
        for color, pl in rink.polylines(step=0.25):
            col = {"red": (60, 60, 210), "blue": (200, 120, 40), "area": (60, 60, 210), "boards": (40, 40, 40)}[color]
            cv2.polylines(base, [self.px(pl)], color == "boards", col, 3 if color in ("blue", "boards") else 2, cv2.LINE_AA)
        for x, y in rink.faceoff_spots():
            cv2.circle(base, tuple(self.px([[x, y]])[0]), 4, (60, 60, 210), -1, cv2.LINE_AA)
        cv2.line(base, (30, height - 12), (30 + int(5 * self.s), height - 12), (60, 60, 60), 2)
        cv2.putText(base, "5 m   |   origin at center ice, positive x right, positive y toward far boards   |   "
                          "blue area = camera field of view", (30 + int(5 * self.s) + 8, height - 7), 0, 0.42,
                    (60, 60, 60), 1, cv2.LINE_AA)
        self.base = base

    def px(self, pts) -> np.ndarray:
        p = np.asarray(pts, float).reshape(-1, 2)
        return np.column_stack([self.cx + p[:, 0] * self.s, self.cy - p[:, 1] * self.s]).round().astype(np.int32)


def camera_footprint(H, rink, W=1920, Hh=1080):
    uu, vv = np.meshgrid(np.linspace(0, W - 1, 33), np.linspace(0, Hh - 1, 19))
    p = image_to_rink(H, np.column_stack([uu.ravel(), vv.ravel()]))
    p = p[np.isfinite(p).all(1)]
    p = np.array([q for q in p if rink.contains(q[0], q[1], 0.0)])
    if len(p) < 3:
        return None
    return cv2.convexHull(p.astype(np.float32)).reshape(-1, 2)


def render(video, f0, f1, fps, ts, trajectories, cal_df, Hs, rink, id_a, id_b, summary, dist, path):
    panel = RinkPanel(rink)
    VW, VH = 1280, 720
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (VW, VH + panel.H))
    if not writer.isOpened():
        raise RuntimeError("Could not create the output MP4.")
    by_frame = dict(tuple(trajectories.groupby("frame_id")))
    dist_i = dist.set_index("frame_id")
    trail = {id_a: [], id_b: []}
    puck_trail = []
    sc = VW / 1920
    try:
        for t, img in read_clip(video, f0, f1):
            valid = bool(cal_df.at[t, "calibration_valid"])
            H = Hs.get(t)
            vis = draw_template(img, H, rink, alpha=0.55) if (valid and H is not None) else img.copy()
            obs = by_frame.get(t, pd.DataFrame(columns=trajectories.columns))
            for r in obs.itertuples():
                if r.object_class == "puck":
                    c = (int(r.u_px), int(r.v_px))
                    rad = int(max(r.x2 - r.x1, r.y2 - r.y1) / 2) + 10
                    cv2.circle(vis, c, rad, (0, 0, 0), 7, cv2.LINE_AA)
                    cv2.circle(vis, c, rad, COL_PUCK, 4, cv2.LINE_AA)
                    cv2.putText(vis, f"puck {r.confidence:.2f}", (c[0] + rad + 4, c[1] + 8), 0, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
                    cv2.putText(vis, f"puck {r.confidence:.2f}", (c[0] + rad + 4, c[1] + 8), 0, 0.8, COL_PUCK, 2, cv2.LINE_AA)
                    continue
                sel = r.track_id in (id_a, id_b)
                col = COL_A if r.track_id == id_a else COL_B if r.track_id == id_b else ((150, 150, 150) if r.role == "referee" else (255, 255, 255))
                cv2.rectangle(vis, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), col, 4 if sel else 1, cv2.LINE_AA)
                label = ("A " if r.track_id == id_a else "B " if r.track_id == id_b else "") + f"ID {r.track_id}" + (" G" if r.role == "goalie" else "")
                cv2.putText(vis, label, (int(r.x1), int(r.y1) - 6), 0, 0.9 if sel else 0.6, col, 3 if sel else 2, cv2.LINE_AA)
                cv2.circle(vis, (int(r.u_px), int(r.v_px)), 9 if sel else 5, (0, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(vis, (int(r.u_px), int(r.v_px)), 9 if sel else 5, (0, 0, 0), 1, cv2.LINE_AA)
            row = cal_df.loc[t]
            if valid:
                txt = (f"VALID calibration | keyframe {int(float(row.keyframe))} ({int(float(row.frames_from_keyframe)):+d} frames) | "
                       f"alignment {row.alignment:.2f} | camera {row.camera_displacement_px:.1f} px/frame")
                col_txt = (0, 200, 0)
            else:
                txt = f"INVALID CALIBRATION: {row.reason}" + (" (shot cut)" if row.cut else "")
                col_txt = (0, 0, 255)
            top = cv2.resize(vis, (VW, VH), interpolation=cv2.INTER_AREA)
            cv2.rectangle(top, (0, VH - 34), (VW, VH), (0, 0, 0), -1)
            cv2.putText(top, txt, (10, VH - 11), 0, 0.62, col_txt, 2, cv2.LINE_AA)
            # Rink panel.
            pan = panel.base.copy()
            d = dist_i.loc[t]
            if valid and H is not None:
                hu = camera_footprint(H, rink)
                if hu is not None:
                    layer = pan.copy()
                    cv2.fillPoly(layer, [panel.px(hu)], (245, 220, 190))
                    pan = cv2.addWeighted(layer, 0.45, pan, 0.55, 0)
                    cv2.polylines(pan, [panel.px(hu)], True, (200, 160, 110), 1, cv2.LINE_AA)
                for r in obs.itertuples():
                    if r.calibration_valid and r.inside_rink and r.object_class != "puck" and r.track_id not in (id_a, id_b):
                        q = tuple(panel.px([[r.x_m, r.y_m]])[0])
                        col = (150, 150, 150) if r.role == "referee" else (60, 60, 60)
                        cv2.circle(pan, q, 7 if r.role == "goalie" else 6, col, -1, cv2.LINE_AA)
                        cv2.putText(pan, str(r.track_id), (q[0] + 7, q[1] - 5), 0, 0.4, col, 1, cv2.LINE_AA)
                for i, col in ((id_a, COL_A), (id_b, COL_B)):
                    xs = d.x_A_m if i == id_a else d.x_B_m
                    ys = d.y_A_m if i == id_a else d.y_B_m
                    if np.isfinite(xs):
                        trail[i].append((t, xs, ys))
                for i, col in ((id_a, COL_A), (id_b, COL_B)):
                    pts = [(x, y) for (tt, x, y) in trail[i] if t - tt <= 1.5 * fps]
                    if len(pts) > 1:
                        cv2.polylines(pan, [panel.px(pts)], False, col, 2, cv2.LINE_AA)
                if d.state == "ok":
                    qa, qb = panel.px([[d.x_A_m, d.y_A_m]])[0], panel.px([[d.x_B_m, d.y_B_m]])[0]
                    cv2.line(pan, tuple(qa), tuple(qb), (30, 30, 30), 2, cv2.LINE_AA)
                    mid = ((qa + qb) / 2).astype(int)
                    pos_txt = (int(mid[0]) - 30, int(min(qa[1], qb[1])) - 22)  # Keep the label above the line between the players.
                    cv2.putText(pan, f"{d.distance_m:.1f} m", pos_txt, 0, 0.8, (255, 255, 255), 5, cv2.LINE_AA)
                    cv2.putText(pan, f"{d.distance_m:.1f} m", pos_txt, 0, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
                for i, col, xs, ys, lab in ((id_a, COL_A, d.x_A_m, d.y_A_m, "A"), (id_b, COL_B, d.x_B_m, d.y_B_m, "B")):
                    if np.isfinite(xs):
                        q = tuple(panel.px([[xs, ys]])[0])
                        cv2.circle(pan, q, 11, col, -1, cv2.LINE_AA)
                        cv2.circle(pan, q, 11, (0, 0, 0), 2, cv2.LINE_AA)
                        cv2.putText(pan, lab, (q[0] - 6, q[1] + 6), 0, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
                # Draw a half-second puck trail and break it after six missing frames.
                pk = obs[(obs.object_class == "puck") & (obs.calibration_valid == 1) & (obs.inside_rink == 1)]
                if len(pk):
                    if puck_trail and t - puck_trail[-1][0] > 6:
                        puck_trail = []
                    puck_trail.append((t, float(pk.x_m.iloc[0]), float(pk.y_m.iloc[0])))
                puck_trail = [e for e in puck_trail if t - e[0] <= 0.5 * fps]
                if len(puck_trail) > 1:
                    cv2.polylines(pan, [panel.px([(x, y) for _, x, y in puck_trail])], False, COL_PUCK, 2, cv2.LINE_AA)
                if len(pk):
                    q = tuple(panel.px([[pk.x_m.iloc[0], pk.y_m.iloc[0]]])[0])
                    cv2.circle(pan, q, 7, (20, 20, 20), -1, cv2.LINE_AA)
                    cv2.circle(pan, q, 9, COL_PUCK, 3, cv2.LINE_AA)
                    cv2.putText(pan, "puck", (q[0] + 11, q[1] + 16), 0, 0.5, (255, 255, 255), 4, cv2.LINE_AA)
                    cv2.putText(pan, "puck", (q[0] + 11, q[1] + 16), 0, 0.5, (150, 0, 150), 1, cv2.LINE_AA)
            else:
                layer = pan.copy()
                cv2.rectangle(layer, (0, panel.header_height), (panel.W, panel.H), (200, 200, 200), -1)
                pan = cv2.addWeighted(layer, 0.5, pan, 0.5, 0)
                cv2.putText(pan, "Uncalibrated: positions excluded", (panel.W // 2 - 230, panel.H // 2), 0, 0.9, (0, 0, 200), 2, cv2.LINE_AA)
                trail = {id_a: [], id_b: []}
                puck_trail = []
            dist_txt = f"{d.distance_m:.2f} m" if d.state == "ok" else f"no data ({d.state})"
            cv2.rectangle(pan, (0, 0), (panel.W, panel.header_height), (30, 30, 30), -1)
            cv2.putText(pan, f"t = {ts[t]:6.3f} s | frame {t} | A = ID {id_a} ({summary.at[id_a, 'role']})  B = ID {id_b} ({summary.at[id_b, 'role']}) | A-B distance: {dist_txt}",
                        (10, 23), 0, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
            writer.write(np.vstack([top, pan]))
    finally:
        writer.release()


if __name__ == "__main__":
    raise SystemExit(main())

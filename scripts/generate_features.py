"""Generate frame-level, per-second and whole-video features from detections and metrics. Distances are in pixels or median skater heights. Counts describe visible detections."""
import argparse
import json
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.legacy_data import input_file

import numpy as np
import pandas as pd

CLASSES = ["player", "goalie", "referee", "puck", "goal", "faceoff", "centriod"]
SKATERS = {"player", "goalie"}


def hull_area(points: np.ndarray) -> float:
    """Compute the convex hull area using a monotone chain. Fewer than three points enclose zero area."""
    if len(points) < 3:
        return 0.0
    pts = sorted(map(tuple, points))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = np.array(lower[:-1] + upper[:-1])
    if len(hull) < 3:
        return 0.0
    x, y = hull[:, 0], hull[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def frame_features(group: pd.DataFrame, width: int, height: int) -> dict:
    row = {f"n_{c}": int((group["class_name"] == c).sum()) for c in CLASSES}
    skaters = group[group["class_name"].isin(SKATERS)]
    players = group[group["class_name"] == "player"]
    pucks = group[group["class_name"] == "puck"]
    goals = group[group["class_name"] == "goal"]

    row["mean_player_confidence"] = float(players["confidence"].mean()) if len(players) else np.nan
    row["mean_puck_confidence"] = float(pucks["confidence"].mean()) if len(pucks) else np.nan

    # Median skater height approximates apparent scale and camera zoom.
    h_med = float(skaters["height"].median()) if len(skaters) else np.nan
    row["median_skater_height_px"] = h_med

    # Spatial distribution of skaters (players and goalies).
    # Use the bottom center of each box as the estimated skate position.
    if len(skaters):
        sx = skaters["center_x"].to_numpy()
        sy = skaters["y2"].to_numpy()
        row["skater_centroid_x_norm"] = float(sx.mean() / width)
        row["skater_centroid_y_norm"] = float(sy.mean() / height)
        row["skater_spread_x_px"] = float(sx.std()) if len(sx) > 1 else 0.0
        row["skater_spread_y_px"] = float(sy.std()) if len(sy) > 1 else 0.0
        pts = np.column_stack([sx, sy])
        row["skater_hull_area_px2"] = hull_area(pts)
        if len(pts) > 1:
            d = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
            np.fill_diagonal(d, np.inf)
            nn = d.min(axis=1)
            row["mean_nearest_skater_px"] = float(nn.mean())
            row["mean_nearest_skater_heights"] = float(nn.mean() / h_med) if h_med else np.nan
        else:
            row["mean_nearest_skater_px"] = np.nan
            row["mean_nearest_skater_heights"] = np.nan
        row["skaters_left_third"] = int((sx < width / 3).sum())
        row["skaters_center_third"] = int(((sx >= width / 3) & (sx < 2 * width / 3)).sum())
        row["skaters_right_third"] = int((sx >= 2 * width / 3).sum())
    else:
        for k in ["skater_centroid_x_norm", "skater_centroid_y_norm", "skater_spread_x_px",
                  "skater_spread_y_px", "mean_nearest_skater_px",
                  "mean_nearest_skater_heights"]:
            row[k] = np.nan
        row["skater_hull_area_px2"] = 0.0
        row["skaters_left_third"] = row["skaters_center_third"] = row["skaters_right_third"] = 0

    # Keep the highest-confidence puck detection in the frame.
    row["puck_detected"] = int(len(pucks) > 0)
    if len(pucks):
        best = pucks.loc[pucks["confidence"].idxmax()]
        px, py = float(best["center_x"]), float(best["center_y"])
        row["puck_x_px"], row["puck_y_px"], row["puck_conf"] = px, py, float(best["confidence"])
        row["puck_x_norm"], row["puck_y_norm"] = px / width, py / height
        row["puck_third"] = "left" if px < width / 3 else ("center" if px < 2 * width / 3 else "right")
        if len(skaters):
            dist = np.sqrt((skaters["center_x"].to_numpy() - px) ** 2 + (skaters["y2"].to_numpy() - py) ** 2)
            row["puck_to_nearest_skater_px"] = float(dist.min())
            row["puck_to_nearest_skater_heights"] = float(dist.min() / h_med) if h_med else np.nan
            row["skaters_within_one_height_of_puck"] = int((dist < h_med).sum()) if h_med else 0
            row["skaters_within_three_heights_of_puck"] = int((dist < 3 * h_med).sum()) if h_med else 0
        else:
            row["puck_to_nearest_skater_px"] = row["puck_to_nearest_skater_heights"] = np.nan
            row["skaters_within_one_height_of_puck"] = row["skaters_within_three_heights_of_puck"] = 0
        if len(goals):
            gd = np.sqrt((goals["center_x"].to_numpy() - px) ** 2 + (goals["center_y"].to_numpy() - py) ** 2)
            row["puck_to_goal_px"] = float(gd.min())
            row["puck_to_goal_heights"] = float(gd.min() / h_med) if h_med else np.nan
        else:
            row["puck_to_goal_px"] = row["puck_to_goal_heights"] = np.nan
    else:
        for k in ["puck_x_px", "puck_y_px", "puck_conf", "puck_x_norm", "puck_y_norm",
                  "puck_to_nearest_skater_px", "puck_to_nearest_skater_heights",
                  "puck_to_goal_px", "puck_to_goal_heights"]:
            row[k] = np.nan
        row["puck_third"] = ""
        row["skaters_within_one_height_of_puck"] = row["skaters_within_three_heights_of_puck"] = 0

    row["goal_visible"] = int(len(goals) > 0)
    row["goalie_visible"] = int(row["n_goalie"] > 0)
    return row


def build(results: Path) -> dict:
    timings = {}
    t0 = time.perf_counter()
    meta = json.loads(input_file(results, "metrics.json").read_text())
    det = pd.read_csv(input_file(results, "detections.csv"))
    width, height = meta["resolution"]
    fps = meta["source_fps"] / meta.get("stride", 1)
    timings["read_s"] = time.perf_counter() - t0

    t1 = time.perf_counter()
    # Include every inferred frame, including frames with zero detections.
    stride = meta.get("stride", 1)
    frame_ids = np.arange(0, meta["decoded_frames"], stride)[: meta["processed_frames"]]
    ts = det.groupby("frame_id")["timestamp_seconds"].first()
    rows = []
    groups = dict(tuple(det.groupby("frame_id")))
    empty = det.iloc[0:0]
    for fid in frame_ids:
        r = {"frame_id": int(fid), "timestamp_s": float(ts.get(fid, fid / meta["source_fps"]))}
        r.update(frame_features(groups.get(fid, empty), width, height))
        rows.append(r)
    frames = pd.DataFrame(rows)
    timings["frame_features_s"] = time.perf_counter() - t1

    t2 = time.perf_counter()
    # Estimate apparent puck speed between consecutive frames containing a puck detection.
    dt = frames["timestamp_s"].diff()
    consecutive = frames["puck_detected"].eq(1) & frames["puck_detected"].shift().eq(1)
    disp = np.sqrt(frames["puck_x_px"].diff() ** 2 + frames["puck_y_px"].diff() ** 2)
    frames["apparent_puck_speed_px_s"] = np.where(consecutive & (dt > 0), disp / dt, np.nan)

    frames["second"] = np.floor(frames["timestamp_s"]).astype(int)
    agg = frames.groupby("second").agg(
        frames=("frame_id", "count"),
        mean_player_count=("n_player", "mean"), max_player_count=("n_player", "max"),
        mean_goalie_count=("n_goalie", "mean"), mean_referee_count=("n_referee", "mean"),
        frames_with_puck_pct=("puck_detected", "mean"),
        goal_visible_pct=("goal_visible", "mean"),
        goalie_visible_pct=("goalie_visible", "mean"),
        mean_puck_x_norm=("puck_x_norm", "mean"), mean_puck_y_norm=("puck_y_norm", "mean"),
        median_apparent_puck_speed_px_s=("apparent_puck_speed_px_s", "median"),
        median_puck_to_nearest_skater_heights=("puck_to_nearest_skater_heights", "median"),
        mean_skaters_within_three_heights_of_puck=("skaters_within_three_heights_of_puck", "mean"),
        mean_skater_spread_x_px=("skater_spread_x_px", "mean"),
        avg_nearest_skater_heights=("mean_nearest_skater_heights", "mean"),
        mean_skater_centroid_x_norm=("skater_centroid_x_norm", "mean"),
        mean_median_skater_height_px=("median_skater_height_px", "mean"),
        mean_player_confidence=("mean_player_confidence", "mean"),
    ).reset_index()
    for col in ["frames_with_puck_pct", "goal_visible_pct", "goalie_visible_pct"]:
        agg[col] = (agg[col] * 100).round(2)
    timings["second_features_s"] = time.perf_counter() - t2

    t3 = time.perf_counter()
    n = len(frames)
    summary = {
        "video": meta["video"], "duration_s": meta["duration_seconds"], "source_fps": meta["source_fps"],
        "resolution": f"{width}x{height}", "inferred_frames": n,
        "frames_without_detections": int((frames[[f"n_{c}" for c in CLASSES]].sum(axis=1) == 0).sum()),
        **{f"detections_{c}": int(frames[f"n_{c}"].sum()) for c in CLASSES},
        "mean_players_per_frame": round(frames["n_player"].mean(), 3),
        "median_players_per_frame": float(frames["n_player"].median()),
        "max_players_per_frame": int(frames["n_player"].max()),
        "frames_with_puck_pct": round(frames["puck_detected"].mean() * 100, 2),
        "frames_with_goal_pct": round(frames["goal_visible"].mean() * 100, 2),
        "frames_with_goalie_pct": round(frames["goalie_visible"].mean() * 100, 2),
        "frames_with_referee_pct": round((frames["n_referee"] > 0).mean() * 100, 2),
        "frames_with_multiple_pucks_pct": round((frames["n_puck"] > 1).mean() * 100, 2),
        "puck_in_left_third_pct": round((frames["puck_third"] == "left").mean() * 100, 2),
        "puck_in_center_third_pct": round((frames["puck_third"] == "center").mean() * 100, 2),
        "puck_in_right_third_pct": round((frames["puck_third"] == "right").mean() * 100, 2),
        "median_puck_to_nearest_skater_heights": round(frames["puck_to_nearest_skater_heights"].median(), 3),
        "median_apparent_puck_speed_px_s": round(frames["apparent_puck_speed_px_s"].median(), 1),
        "median_nearest_skater_heights": round(frames["mean_nearest_skater_heights"].median(), 3),
        "median_skater_height_px": round(frames["median_skater_height_px"].median(), 1),
        "mean_player_confidence": round(frames["mean_player_confidence"].mean(), 4),
        "mean_puck_confidence": round(frames["mean_puck_confidence"].mean(), 4),
    }
    timings["summary_s"] = time.perf_counter() - t3

    t4 = time.perf_counter()
    out = results / "features"
    out.mkdir(exist_ok=True)
    frames.to_csv(out / "frame_features.csv", index=False, float_format="%.4f")
    agg.to_csv(out / "second_features.csv", index=False, float_format="%.4f")
    pd.DataFrame([summary]).to_csv(out / "video_summary.csv", index=False)
    pd.DataFrame(DICTIONARY, columns=["feature", "table", "unit", "description", "target", "limitation"]).to_csv(
        out / "feature_dictionary.csv", index=False)
    timings["write_s"] = time.perf_counter() - t4
    timings["total_s"] = time.perf_counter() - t0
    timings["detection_rows"] = int(len(det))
    timings["frame_feature_rows"] = n
    timings["second_feature_rows"] = int(len(agg))
    (out / "feature_timings.json").write_text(json.dumps(timings, indent=2) + "\n")
    return {"timings": timings, "summary": summary}


L_PX = "Image pixels depend on camera zoom and motion. Rink calibration is required for physical distances."
L_CNT = "Visible objects per frame may include false positives and missed detections. Individuals may appear repeatedly."
DICTIONARY = [
    ["frame_id", "frame", "index", "Original frame index starting at zero", "Reference", "Locates the frame in the annotated video"],
    ["timestamp_s", "frame", "s", "Frame timestamp in the video", "Reference", "Estimated when PTS does not increase"],
    ["n_player / n_goalie / n_referee", "frame", "count", "Detections per class in this frame", "Tracking and training analysis", L_CNT],
    ["n_puck", "frame", "count", "Puck detections. Multiple detections can include false positives such as sticks", "Possession and shots", L_CNT],
    ["n_goal / n_faceoff / n_centriod", "frame", "count", "Visible rink markings", "Zone context and landmarks for future calibration", L_CNT],
    ["mean_player_confidence / mean_puck_confidence", "frame", "0–1", "Mean detection confidence for the class", "Data quality", "Confidence alone cannot measure accuracy"],
    ["median_skater_height_px", "frame", "px", "Median skater box height, a proxy for zoom and camera distance", "Scale normalization and shot framing", L_PX],
    ["skater_centroid_x_norm / _y_norm", "frame", "0–1", "Centroid of skaters' skate positions in the image", "Play location", L_PX],
    ["skater_spread_x_px / _y_px", "frame", "px", "Standard deviation of skater positions", "Spacing and compactness", L_PX],
    ["skater_hull_area_px2", "frame", "px²", "Area of the skaters' convex hull", "Space occupation", L_PX],
    ["mean_nearest_skater_px / _heights", "frame", "px / skater heights", "Mean distance to the nearest skater on either team", "Pressure and spacing", "Includes both teams. Team assignment is unavailable"],
    ["skaters_left_third / _center / _right", "frame", "count", "Skaters in each horizontal third of the image", "Spatial distribution", "Image thirds depend on camera framing"],
    ["puck_detected", "frame", "0/1", "At least one puck detection in this frame", "Puck visibility", "The puck may be hidden or misidentified"],
    ["puck_x_px / puck_y_px / puck_x_norm / puck_y_norm / puck_conf", "frame", "px / 0–1", "Position of the highest-confidence puck detection", "Possession and shots", L_PX],
    ["puck_third", "frame", "left/center/right", "Horizontal third of the image containing the puck", "Approximate image region", "Image thirds depend on camera framing"],
    ["puck_to_nearest_skater_px / _heights", "frame", "px / skater heights", "Distance from the puck to the nearest skater", "Possession and contested pucks", "Individual identity and team are unknown"],
    ["skaters_within_one_height_of_puck / _three_heights", "frame", "count", "Skaters near the puck", "Pressure on the puck carrier", "Radius in apparent skater heights as an approximate image scale"],
    ["puck_to_goal_px / _heights", "frame", "px / skater heights", "Distance from the puck to the nearest visible goal", "Scoring threat and expected-goals research", "Requires a visible goal"],
    ["goal_visible / goalie_visible", "frame", "0/1", "Goal or goaltender detected", "Offensive and defensive zone context", "Depends on framing"],
    ["apparent_puck_speed_px_s", "frame", "px/s", "Puck displacement between consecutive frames", "Pass and shot speed", "Includes camera motion and jumps between different puck detections"],
    ["second and aggregates (mean, max, percentage, median)", "second", "mixed", "One-second summary of frame-level features", "Time series for downstream models", "Inherits the limitations of the frame-level features"],
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate tabular features from HockeyAI detections")
    parser.add_argument("--results", required=True, type=Path)
    args = parser.parse_args()
    result = build(args.results)
    print(json.dumps(result["timings"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

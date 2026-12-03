"""Export annotated example frames and independently recompute their features from detections. Compare ten complete sample observations against the saved frame table."""
import argparse
import math
import statistics
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.legacy_data import input_file, read_table

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

SKATERS = ("player", "goalie")
CLASSES = ["player", "goalie", "referee", "puck", "goal", "faceoff", "centriod"]
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_B = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"

# Ten distinct observations with complete data in the first fifteen seconds of the reference clip.
EXAMPLES = [
    (503, "Play A: first complete frame, two players with the puck far from both"),
    (507, "Play A: high-confidence puck detection (0.64)"),
    (510, "Play A: final observation as the puck approaches the goal"),
    (615, "Play B: first complete frame with six players"),
    (619, "Play B: puck about 1.4 skater heights from the nearest player"),
    (624, "Play B: first frame with one player within one skater height of the puck"),
    (625, "Anomaly: the puck jumps left (possible false positive)"),
    (626, "Two puck detections. The higher-confidence puck is used and the preceding jump inflates its speed estimate"),
    (633, "Closest puck to a skater in this segment (0.36 skater heights)"),
    (644, "Puck detected far from play (possible false positive, 2.5 skater heights)"),
]

# BGR
YELLOW, CYAN, MAGENTA = (0, 230, 255), (255, 220, 0), (255, 0, 255)
GREEN, BLUE, RED, ORANGE, WHITE, GREY = (0, 220, 0), (255, 120, 0), (0, 0, 255), (0, 150, 255), (255, 255, 255), (170, 170, 170)


def recalculate(g: pd.DataFrame, prev: pd.DataFrame, ts: float, ts_prev: float, W: int, H: int) -> tuple[dict, dict]:
    """Independently recompute one frame's features and return values and geometry."""
    v, geo = {}, {}
    for c in CLASSES:
        v[f"n_{c}"] = int((g.class_name == c).sum())
    sk = g[g.class_name.isin(SKATERS)]
    pl = g[g.class_name == "player"]
    pk = g[g.class_name == "puck"]
    go = g[g.class_name == "goal"]
    v["mean_player_confidence"] = statistics.fmean(pl.confidence) if len(pl) else math.nan
    v["mean_puck_confidence"] = statistics.fmean(pk.confidence) if len(pk) else math.nan

    feet = [((r.x1 + r.x2) / 2, r.y2) for r in sk.itertuples()]
    heights = [r.y2 - r.y1 for r in sk.itertuples()]
    h = statistics.median(heights) if heights else math.nan
    v["median_skater_height_px"] = h
    xs, ys = [p[0] for p in feet], [p[1] for p in feet]
    v["skater_centroid_x_norm"] = statistics.fmean(xs) / W
    v["skater_centroid_y_norm"] = statistics.fmean(ys) / H
    v["skater_spread_x_px"] = statistics.pstdev(xs)
    v["skater_spread_y_px"] = statistics.pstdev(ys)
    pts = np.array(feet, dtype=np.float64)
    hull = cv2.convexHull(pts.astype(np.float32)) if len(pts) >= 3 else None
    v["skater_hull_area_px2"] = float(cv2.contourArea(hull)) if hull is not None else 0.0
    neighbors = []
    for i, a in enumerate(feet):
        j = min((k for k in range(len(feet)) if k != i), key=lambda k: math.dist(a, feet[k]))
        neighbors.append((i, j, math.dist(a, feet[j])))
    v["mean_nearest_skater_px"] = statistics.fmean(d for _, _, d in neighbors)
    v["mean_nearest_skater_heights"] = v["mean_nearest_skater_px"] / h
    v["skaters_left_third"] = sum(x < W / 3 for x in xs)
    v["skaters_center_third"] = sum(W / 3 <= x < 2 * W / 3 for x in xs)
    v["skaters_right_third"] = sum(x >= 2 * W / 3 for x in xs)

    best = pk.loc[pk.confidence.idxmax()]
    puck = ((best.x1 + best.x2) / 2, (best.y1 + best.y2) / 2)
    v["puck_detected"] = 1
    v["puck_x_px"], v["puck_y_px"], v["puck_conf"] = puck[0], puck[1], float(best.confidence)
    v["puck_x_norm"], v["puck_y_norm"] = puck[0] / W, puck[1] / H
    dists = [math.dist(puck, f) for f in feet]
    i_min = int(np.argmin(dists))
    v["puck_to_nearest_skater_px"] = dists[i_min]
    v["puck_to_nearest_skater_heights"] = dists[i_min] / h
    goal_centers = [((r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2) for r in go.itertuples()]
    dgo = [math.dist(puck, c) for c in goal_centers]
    j_go = int(np.argmin(dgo))
    v["puck_to_goal_px"] = dgo[j_go]
    v["puck_to_goal_heights"] = dgo[j_go] / h
    v["puck_third"] = "left" if puck[0] < W / 3 else ("center" if puck[0] < 2 * W / 3 else "right")
    v["skaters_within_one_height_of_puck"] = sum(d < h for d in dists)
    v["skaters_within_three_heights_of_puck"] = sum(d < 3 * h for d in dists)
    v["goal_visible"] = int(len(go) > 0)
    v["goalie_visible"] = int(v["n_goalie"] > 0)

    pp = prev[prev.class_name == "puck"]
    bp = pp.loc[pp.confidence.idxmax()]
    puck_prev = ((bp.x1 + bp.x2) / 2, (bp.y1 + bp.y2) / 2)
    v["apparent_puck_speed_px_s"] = math.dist(puck, puck_prev) / (ts - ts_prev)
    v["second"] = math.floor(ts)  # Use full-precision timestamps from the detection table.

    geo.update(feet=feet, h=h, hull=hull, neighbors=neighbors, puck=puck, all_pucks=pk,
               near=feet[i_min], goal=goal_centers[j_go], puck_prev=puck_prev,
               centroid=(statistics.fmean(xs), statistics.fmean(ys)))
    return v, geo


def matches(a, b) -> bool:
    if isinstance(a, str) or isinstance(b, str):
        return str(a) == str(b)
    return abs(float(a) - float(b)) <= 1e-3 + 1e-5 * abs(float(b))


def draw(img: np.ndarray, geo: dict, W: int) -> np.ndarray:
    o = img.copy()
    for x in (W / 3, 2 * W / 3):
        for y0 in range(0, img.shape[0], 30):
            cv2.line(o, (int(x), y0), (int(x), y0 + 15), GREY, 2)
    if geo["hull"] is not None:
        cv2.polylines(o, [geo["hull"].astype(np.int32)], True, CYAN, 2, cv2.LINE_AA)
    for i, j, _ in geo["neighbors"]:
        a, b = geo["feet"][i], geo["feet"][j]
        cv2.line(o, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), MAGENTA, 1, cv2.LINE_AA)
    for f in geo["feet"]:
        cv2.circle(o, (int(f[0]), int(f[1])), 7, YELLOW, -1, cv2.LINE_AA)
    cx, cy = map(int, geo["centroid"])
    cv2.drawMarker(o, (cx, cy), YELLOW, cv2.MARKER_CROSS, 26, 3)
    p = tuple(map(int, geo["puck"]))
    for r in (geo["h"], 3 * geo["h"]):
        cv2.circle(o, p, int(r), ORANGE, 2, cv2.LINE_AA)
    pc = tuple(map(int, geo["near"]))
    cv2.line(o, p, pc, GREEN, 3, cv2.LINE_AA)
    pg = tuple(map(int, geo["goal"]))
    cv2.line(o, p, pg, BLUE, 3, cv2.LINE_AA)
    cv2.circle(o, pg, 8, BLUE, -1, cv2.LINE_AA)
    pv = tuple(map(int, geo["puck_prev"]))
    cv2.circle(o, pv, 10, RED, 2, cv2.LINE_AA)
    cv2.arrowedLine(o, pv, p, RED, 2, cv2.LINE_AA, tipLength=min(0.5, 22 / max(math.dist(pv, p), 1)))
    for r in geo["all_pucks"].itertuples():
        q = (int((r.x1 + r.x2) / 2), int((r.y1 + r.y2) / 2))
        cv2.circle(o, q, 14, WHITE, 1, cv2.LINE_AA)
    cv2.circle(o, p, 9, RED, -1, cv2.LINE_AA)
    return o


def panel(img_bgr, k, fid, ts, case, rows, geo):
    H = img_bgr.shape[0]
    PW = 900
    canvas = Image.new("RGB", (img_bgr.shape[1] + PW, H), (24, 28, 34))
    canvas.paste(Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)), (0, 0))
    d = ImageDraw.Draw(canvas)
    f_t, f_b, f_s = ImageFont.truetype(FONT_B, 30), ImageFont.truetype(FONT_B, 17), ImageFont.truetype(FONT, 17)
    f_l = ImageFont.truetype(FONT, 22)
    # Frame heading.
    d.rectangle([0, 0, img_bgr.shape[1], 76], fill=(0, 0, 0))
    d.text((16, 8), f"Example {k}  |  frame_id {fid}  |  t = {ts:.4f} s", font=f_t, fill=(255, 255, 255))
    d.text((16, 46), case, font=f_l, fill=(255, 210, 120))
    # Geometry legend.
    legend_entries = [((255, 230, 0), "skate positions (bottom center) / + centroid"), ((0, 220, 255), "convex hull"),
           ((255, 0, 255), "nearest neighbor"), ((0, 220, 0), "puck to nearest skater"),
           ((0, 120, 255), "puck to goal center"), ((255, 150, 0), "radii of one and three skater heights"),
           ((255, 0, 0), "selected puck / arrow from its position in the previous frame"),
           ((255, 255, 255), "all puck detections"), ((170, 170, 170), "horizontal image thirds")]
    y0 = H - 16 - 28 * len(legend_entries)
    d.rectangle([0, y0 - 10, 640, H], fill=(0, 0, 0))
    for i, (c, t) in enumerate(legend_entries):
        d.rectangle([14, y0 + i * 28 + 4, 34, y0 + i * 28 + 20], fill=c)
        d.text((44, y0 + i * 28), t, font=f_s, fill=(255, 255, 255))
    # Distance labels.
    m = lambda a, b: ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    for (a, b), col, val in (((geo["puck"], geo["near"]), (0, 220, 0), rows["puck_to_nearest_skater_px"]),
                             ((geo["puck"], geo["goal"]), (0, 120, 255), rows["puck_to_goal_px"])):
        x, y = m(a, b)
        t = f"{val:.1f} px"
        bb = d.textbbox((x + 8, y), t, font=f_l)
        d.rectangle([bb[0] - 4, bb[1] - 3, bb[2] + 4, bb[3] + 3], fill=(0, 0, 0))
        d.text((x + 8, y), t, font=f_l, fill=col)
    # Feature comparison table.
    X = img_bgr.shape[1] + 18
    d.text((X, 14), "Verification: CSV versus independent recalculation", font=ImageFont.truetype(FONT_B, 24), fill=(255, 255, 255))
    d.text((X, 46), "from detections.csv (independent implementation)", font=f_s, fill=(170, 180, 190))
    d.text((X, 76), "feature", font=f_b, fill=(150, 200, 255))
    d.text((X + 470, 76), "CSV", font=f_b, fill=(150, 200, 255))
    d.text((X + 610, 76), "recalc.", font=f_b, fill=(150, 200, 255))
    d.text((X + 790, 76), "ok", font=f_b, fill=(150, 200, 255))
    fmt = lambda x: x if isinstance(x, str) else (f"{x:.0f}" if float(x).is_integer() and abs(x) < 1e6 else f"{x:.4f}")
    y = 102
    for name, (csv_v, rec_v, ok) in rows["_table"].items():
        d.text((X, y), name, font=f_s, fill=(230, 230, 230))
        d.text((X + 470, y), fmt(csv_v), font=f_s, fill=(230, 230, 230))
        d.text((X + 610, y), fmt(rec_v), font=f_s, fill=(230, 230, 230))
        d.text((X + 790, y), "yes" if ok else "NO", font=f_b, fill=(90, 220, 120) if ok else (255, 90, 90))
        y += 25.5
    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--seconds", type=float, default=15)
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    out = a.results / f"demo_{a.seconds:g}s"
    out.mkdir()  # Keep previous demonstration runs intact.
    (out / "frames").mkdir()
    (out / "verification").mkdir()

    feats = read_table(a.results / "features", "frame_features.csv")
    sel = feats[feats.timestamp_s < a.seconds]
    ids = set(sel.frame_id)
    examples = dict(EXAMPLES)
    assert set(examples) <= ids and not sel.set_index("frame_id").loc[list(examples)].isna().any().any()

    det = pd.read_csv(input_file(a.results, "detections.csv"))
    det = det[det.frame_id <= sel.frame_id.max()]
    cap = cv2.VideoCapture(str(input_file(a.results, "annotated_video.mp4")))
    W, H = int(cap.get(3)), int(cap.get(4))
    fr = feats.set_index("frame_id")

    csv_rows, n, k = [], 0, 0
    fid = 0
    while fid <= sel.frame_id.max():
        ok, img = cap.read()
        if not ok:
            raise RuntimeError(f"Could not read frame {fid}")
        if fid in ids:
            ts = float(fr.at[fid, "timestamp_s"])
            cv2.imwrite(str(out / "frames" / f"frame_{fid:06d}_t{ts:07.3f}s.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            n += 1
            if fid in examples:
                k = [e[0] for e in EXAMPLES].index(fid) + 1
                g, prev = det[det.frame_id == fid], det[det.frame_id == fid - 1]
                rec, geo = recalculate(g, prev, float(g.timestamp_seconds.iloc[0]), float(prev.timestamp_seconds.iloc[0]), W, H)
                table = {}
                for col in [c for c in feats.columns if c not in ("frame_id", "timestamp_s")]:
                    cv_, rv = fr.at[fid, col], rec[col]
                    okc = matches(rv, cv_)
                    table[col] = (cv_, rv, okc)
                    csv_rows.append({"example": k, "frame_id": fid, "timestamp_s": ts, "case": examples[fid],
                                      "feature": col, "csv_value": cv_, "recalculated_value": rv,
                                      "difference": "" if isinstance(rv, str) else float(rv) - float(cv_),
                                      "matches": int(okc)})
                vals = dict(rec, _table=table)
                canvas = panel(draw(img, geo, W), k, fid, ts, examples[fid], vals, geo)
                cv2.imwrite(str(out / "verification" / f"example_{k:02d}_frame_{fid:06d}.jpg"), canvas,
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
        fid += 1
    cap.release()
    v = pd.DataFrame(csv_rows)
    v.to_csv(out / "verification" / "verified_examples.csv", index=False)
    print(f"frames exported: {n}  examples: {v.example.nunique()}  comparisons: {len(v)}  "
          f"matches: {int(v.matches.sum())}  mismatches: {int((v.matches == 0).sum())}  "
          f"elapsed: {time.perf_counter() - t0:.1f} s")
    if (v.matches == 0).any():
        print(v[v.matches == 0][["example", "frame_id", "feature", "csv_value", "recalculated_value"]].to_string())


if __name__ == "__main__":
    main()

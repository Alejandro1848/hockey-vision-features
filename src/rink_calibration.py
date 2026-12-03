"""Calibrate from rink landmarks in selected video frames. Extract a reference image, mark fitting and check points, then verify the fitted overlay and held-out error in meters."""
if __package__ in {None, ""}:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src import ROOT
from src.legacy_data import translate_record
from src.homography import held_out_error, estimate_homography, rink_to_image
from src.rink import Rink, load_rink

COLORS = {"red": (40, 40, 230), "blue": (220, 120, 30), "area": (40, 40, 230), "boards": (0, 200, 255)}

# Stable identifiers determine menu order and maintain compatibility with saved calibrations.
LANDMARK_LABELS = {
    "crease_tip_right": "Tip of right goal crease",
    "crease_tip_left": "Tip of left goal crease",
    "blue_line_right_boards_near": "Right blue line at near boards",
    "blue_line_right_boards_far": "Right blue line at far boards",
    "blue_line_left_boards_near": "Left blue line at near boards",
    "blue_line_left_boards_far": "Left blue line at far boards",
    "center": "Center ice faceoff spot",
    "center_circle_edge_near": "Near edge of center circle",
    "center_circle_edge_far": "Far edge of center circle",
    "hash_right_near_outer": "Outer hash marks on near right circle",
    "hash_right_near_inner": "Inner hash marks on near right circle",
    "hash_right_far_outer": "Outer hash marks on far right circle",
    "hash_right_far_inner": "Inner hash marks on far right circle",
    "hash_left_near_outer": "Outer hash marks on near left circle",
    "hash_left_near_inner": "Inner hash marks on near left circle",
    "hash_left_far_outer": "Outer hash marks on far left circle",
    "hash_left_far_inner": "Inner hash marks on far left circle",
    "center_line_boards_near": "Center line at near boards",
    "center_line_boards_far": "Center line at far boards",
    "goal_line_right_boards_near": "Right goal line at near boards",
    "goal_line_right_boards_far": "Right goal line at far boards",
    "goal_line_left_boards_near": "Left goal line at near boards",
    "goal_line_left_boards_far": "Left goal line at far boards",
    "goalpost_right_near": "Near post of right goal",
    "goalpost_right_far": "Far post of right goal",
    "goalpost_left_near": "Near post of left goal",
    "goalpost_left_far": "Far post of left goal",
    "neutral_spot_right_near": "Near right neutral-zone faceoff spot",
    "neutral_spot_right_far": "Far right neutral-zone faceoff spot",
    "neutral_spot_left_near": "Near left neutral-zone faceoff spot",
    "neutral_spot_left_far": "Far left neutral-zone faceoff spot",
    "zone_spot_right_near": "Near right end-zone faceoff spot",
    "zone_spot_right_far": "Far right end-zone faceoff spot",
    "zone_spot_left_near": "Near left end-zone faceoff spot",
    "zone_spot_left_far": "Far left end-zone faceoff spot",
}


def project_path(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def video_path(path) -> Path:
    video = project_path(path)
    for old, new in (("input", "entrada"), ("entrada", "input")):
        if not video.exists() and video.parent == ROOT / "videos" / old:
            alternate = ROOT / "videos" / new / video.name
            if alternate.is_file():
                return alternate
    return video


def read_frame(video: Path, frame_id: int) -> np.ndarray:
    """Decode sequentially for reliable reads from fragmented MP4 files."""
    cap = cv2.VideoCapture(str(video))
    try:
        for i in range(frame_id + 1):
            ok, f = cap.read()
            if not ok:
                raise ValueError(f"Could not read frame {i} of {video}")
        return f
    finally:
        cap.release()


def refine_red_dot(img: np.ndarray, u: float, v: float, radius: int = 30) -> tuple[float, float]:
    """Find the centroid of the red faceoff dot nearest the click."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(0, int(u - radius)), max(0, int(v - radius)), min(w, int(u + radius)), min(h, int(v + radius))
    win = img[y0:y1, x0:x1].astype(np.int16)
    redness = win[..., 2] - (win[..., 0] + win[..., 1]) / 2
    red = redness > max(10.0, 0.5 * float(redness.max()))  # Use a local threshold because distant dots can be faint.
    n, lab, stats, cent = cv2.connectedComponentsWithStats(red.astype(np.uint8))
    if n <= 1:
        return u, v
    c = min(range(1, n), key=lambda k: np.hypot(cent[k][0] + x0 - u, cent[k][1] + y0 - v) - 0.01 * stats[k, 4])
    return float(cent[c][0] + x0), float(cent[c][1] + y0)


def load_calibration(path: Path) -> dict:
    return translate_record(json.loads(Path(path).read_text(encoding="utf-8")))


def calibrate_frame(kf: dict, rink: Rink, threshold_m: float) -> dict:
    """Fit the homography to fitting points and evaluate held-out points and line references."""
    landmarks = rink.landmarks()
    fitting_points = [p for p in kf["points"] if p.get("use", "fit") == "fit"]
    line_refs = [r for r in kf.get("references", []) if r.get("use") == "fit" and r["kind"] in ("line_x", "line_y")]
    lines = [{"u": r["u"], "v": r["v"], "kind": r["kind"], "value": r["x_m"] if r["kind"] == "line_x" else r["y_m"]}
              for r in line_refs]
    res = estimate_homography([[p["u"], p["v"]] for p in fitting_points], [landmarks[p["landmark"]] for p in fitting_points], threshold_m, lines or None)
    H = res["H"]
    held_out = []
    for p in kf["points"]:
        if p.get("use") == "check":
            x, y = landmarks[p["landmark"]]
            held_out.append({"name": p["landmark"], "kind": "point", "landmark_status": rink.landmark_status(p["landmark"]),
                             "error_m": held_out_error(H, {"u": p["u"], "v": p["v"], "x_m": x, "y_m": y})})
    for r in kf.get("references", []):
        if r.get("use") == "fit":
            continue
        held_out.append({"name": r.get("note", r["kind"]), "kind": r["kind"], "landmark_status": r.get("state", "verified"),
                         "error_m": held_out_error(H, r)})
    fit = [{"name": p["landmark"], "residual_m": float(r), "inlier": bool(i), "landmark_status": rink.landmark_status(p["landmark"])}
              for p, r, i in zip(fitting_points, res["residuals_m"], res["inliers"])]
    fit += [{"name": r.get("note", r["kind"]) + " (line)", "residual_m": e, "inlier": True,
                "landmark_status": r.get("state", "verified")} for r, e in zip(line_refs, res["line_residuals_m"])]
    return {"frame_id": kf["frame_id"], "H": H, "method": res["method"], "distribution": res["distribution"],
            "rmse_inliers_m": res["rmse_inliers_m"], "fit": fit, "held_out": held_out}


def draw_template(img: np.ndarray, H: np.ndarray, rink: Rink, alpha: float = 0.75, thickness: int = 2) -> np.ndarray:
    """Project the rink template back onto the video using the inverse homography."""
    layer = img.copy()
    h, w = img.shape[:2]
    for color, pl in rink.polylines():
        dens = []
        for a, b in zip(pl[:-1], pl[1:]):
            n = max(2, int(np.hypot(*(b - a)) / 0.5))
            dens.append(a + (b - a) * np.linspace(0, 1, n)[:, None])
        p = rink_to_image(H, np.vstack(dens))  # Discard points behind the camera.
        ok = np.isfinite(p).all(1)
        segs, cur = [], []
        for q, valid in zip(p, ok):
            if valid and -w <= q[0] <= 2 * w and -h <= q[1] <= 2 * h:
                cur.append(q)
            elif cur:
                segs.append(cur)
                cur = []
        if cur:
            segs.append(cur)
        for s in segs:
            if len(s) > 1:
                cv2.polylines(layer, [np.round(np.array(s)).astype(np.int32)], False, COLORS[color], thickness, cv2.LINE_AA)
    for x, y in rink.faceoff_spots():
        q = rink_to_image(H, [[x, y]])[0]
        if np.isfinite(q).all() and 0 <= q[0] < w and 0 <= q[1] < h:
            cv2.circle(layer, tuple(np.round(q).astype(int)), 6, (40, 40, 230), 2, cv2.LINE_AA)
    return cv2.addWeighted(layer, alpha, img, 1 - alpha, 0)


def draw_correspondences(img: np.ndarray, kf: dict, H: np.ndarray, rink: Rink) -> np.ndarray:
    """Draw fitting points in green and held-out points in magenta, along with reprojected positions."""
    out = img.copy()
    landmarks = rink.landmarks()
    for p in kf["points"]:
        draw_landmark(out, p)
        q = rink_to_image(H, [landmarks[p["landmark"]]])[0]
        if np.isfinite(q).all():
            cv2.drawMarker(out, tuple(np.round(q).astype(int)), (0, 255, 255), cv2.MARKER_CROSS, 14, 2)
    for r in kf.get("references", []):
        cv2.drawMarker(out, (int(r["u"]), int(r["v"])), (255, 0, 255), cv2.MARKER_DIAMOND, 14, 2)
    return out


def draw_landmark(img: np.ndarray, point: dict) -> None:
    x, y = int(point["u"]), int(point["v"])
    color = (0, 220, 0) if point.get("use", "fit") == "fit" else (255, 0, 255)
    label = LANDMARK_LABELS[point["landmark"]]
    source = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.65
    (width, height), _ = cv2.getTextSize(label, source, scale, 1)
    origin = (max(2, min(x + 10, img.shape[1] - width - 3)), max(height + 2, y - 10))
    cv2.circle(img, (x, y), 8, color, 2, cv2.LINE_AA)
    cv2.putText(img, label, origin, source, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, label, origin, source, scale, color, 1, cv2.LINE_AA)


# --------------------------------------------------------------------------------------------
# Interactive marking window.
# --------------------------------------------------------------------------------------------

def mark(video: Path, frame_id: int, output: Path, rink: Rink) -> None:
    """Cycle landmarks with n/p, click to mark, r to change use, f to refine the dot, u to undo, s to save and q to quit."""
    img = read_frame(video, frame_id)
    names = list(LANDMARK_LABELS)
    data = load_calibration(output) if output.exists() else {
        "video": str(video), "rink": "config/nhl_rink.json", "ransac_threshold_m": 0.5,
        "excluded_regions_px": [[0, 0, img.shape[1], 165]], "keyframes": []}
    kf = next((k for k in data["keyframes"] if k["frame_id"] == frame_id), None)
    if kf is None:
        kf = {"frame_id": frame_id, "role": "calibration", "points": [], "references": []}
        data["keyframes"].append(kf)
    state = {"i": 0, "use": "fit"}

    def click(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            kf["points"] = [p for p in kf["points"] if p["landmark"] != names[state["i"]]]
            kf["points"].append({"landmark": names[state["i"]], "u": float(x), "v": float(y), "use": state["use"]})

    window = "Rink calibration"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, click)
    while True:
        vis = img.copy()
        for p in kf["points"]:
            draw_landmark(vis, p)
        label = LANDMARK_LABELS[names[state["i"]]]
        use = "fit" if state["use"] == "fit" else "check"
        cv2.rectangle(vis, (0, vis.shape[0] - 52), (vis.shape[1], vis.shape[0]), (0, 0, 0), -1)
        cv2.putText(vis, f"[{state['i'] + 1}/{len(names)}] {label}  |  Use: {use}",
                    (10, vis.shape[0] - 31), 0, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(vis, "n/p: next/previous  click: mark  r: fit/check  f: refine  u: undo  s: save  q: quit",
                    (10, vis.shape[0] - 9), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(window, vis)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("n"):
            state["i"] = (state["i"] + 1) % len(names)
        elif k == ord("p"):
            state["i"] = (state["i"] - 1) % len(names)
        elif k == ord("r"):
            state["use"] = "check" if state["use"] == "fit" else "fit"
        elif k == ord("u") and kf["points"]:
            kf["points"].pop()
        elif k == ord("f") and kf["points"]:
            p = kf["points"][-1]
            p["u"], p["v"] = refine_red_dot(img, p["u"], p["v"])
        elif k == ord("s"):
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"Saved: {output}")
        elif k == ord("q"):
            break
    cv2.destroyAllWindows()


def verify(calibration: Path, output: Path) -> list[dict]:
    data = load_calibration(calibration)
    rink = load_rink(project_path(data.get("rink", "config/nhl_rink.json")))
    video = video_path(data["video"])
    output.mkdir(parents=True, exist_ok=True)
    out = []
    for kf in data["keyframes"]:
        if kf.get("role", "calibration") != "calibration":
            continue  # The projection command evaluates validation frames after propagating the calibration.
        r = calibrate_frame(kf, rink, data.get("ransac_threshold_m", 0.5))
        img = read_frame(video, kf["frame_id"])
        vis = draw_correspondences(draw_template(img, r["H"], rink), kf, r["H"], rink)
        cv2.imwrite(str(output / f"overlay_frame_{kf['frame_id']:06d}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"frame {kf['frame_id']} ({kf.get('role', 'calibration')}): {r['method']}, fitting RMSE {r['rmse_inliers_m']:.3f} m")
        for a in r["fit"]:
            print(f"   fit  {a['name']:<40} residual {a['residual_m']:.3f} m  inlier={a['inlier']}")
        for a in r["held_out"]:
            print(f"   check {a['name']:<40} error   {a['error_m']:.3f} m  ({a['kind']}, {a['landmark_status']})")
        out.append(r)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--video", required=True)
    e.add_argument("--frame", type=int, required=True)
    e.add_argument("--output", required=True)
    m = sub.add_parser("mark")
    m.add_argument("--video", required=True)
    m.add_argument("--frame", type=int, required=True)
    m.add_argument("--calibration", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--calibration", required=True)
    v.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "extract":
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(a.output, read_frame(video_path(a.video), a.frame))
        print(a.output)
    elif a.cmd == "mark":
        mark(video_path(a.video), a.frame, project_path(a.calibration), load_rink())
    else:
        verify(project_path(a.calibration), project_path(a.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

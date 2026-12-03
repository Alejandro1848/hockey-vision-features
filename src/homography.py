"""Map original video pixels to rink meters and estimate camera motion. Ultralytics reverses letterboxing before exporting detection boxes."""
import itertools
import math

import cv2
import numpy as np


def distance_m(xa: float, ya: float, xb: float, yb: float) -> float:
    """Euclidean distance between two rink positions in meters."""
    return math.sqrt((xa - xb) ** 2 + (ya - yb) ** 2)


def project(H: np.ndarray, pts) -> np.ndarray:
    """Project N-by-2 points; return NaN when the homogeneous denominator approaches zero."""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    with np.errstate(all="ignore"):
        hom = np.column_stack([p, np.ones(len(p))]) @ H.T
        w = hom[:, 2]
        out = np.full((len(p), 2), np.nan)
        ok = np.isfinite(hom).all(1) & (np.abs(w) > 1e-12)
        out[ok] = hom[ok, :2] / w[ok, None]
    return out


def rink_to_image(H: np.ndarray, pts_m, uv_ref=(960.0, 900.0)) -> np.ndarray:
    """Project rink points with the inverse homography. Retain the homogeneous sign of a visible ice pixel to exclude points behind the camera."""
    Hinv = np.linalg.inv(H)
    ref = project(H, [uv_ref])[0]
    w_ref = (Hinv @ np.r_[ref, 1.0])[2]
    p = np.asarray(pts_m, dtype=np.float64).reshape(-1, 2)
    hom = np.column_stack([p, np.ones(len(p))]) @ Hinv.T
    out = np.full((len(p), 2), np.nan)
    ok = (np.sign(hom[:, 2]) == np.sign(w_ref)) & (np.abs(hom[:, 2]) > 1e-12)
    out[ok] = hom[ok, :2] / hom[ok, 2:3]
    return out


def image_to_rink(H: np.ndarray, pts_uv, uv_ref=(960.0, 900.0)) -> np.ndarray:
    """Project pixels to rink meters. Exclude points above the horizon using a visible ice pixel as a reference."""
    p = np.asarray(pts_uv, dtype=np.float64).reshape(-1, 2)
    hom = np.column_stack([p, np.ones(len(p))]) @ H.T
    w_ref = (H @ np.r_[uv_ref, 1.0])[2]
    out = np.full((len(p), 2), np.nan)
    ok = (np.sign(hom[:, 2]) == np.sign(w_ref)) & (np.abs(hom[:, 2]) > 1e-12)
    out[ok] = hom[ok, :2] / hom[ok, 2:3]
    return out


def ice_mask(img_bgr, dilation_px: int = 45) -> np.ndarray | None:
    """Mask bright, low-saturation ice and boards. Return None if too little ice is visible."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    bright = ((hsv[..., 2] > 150) & (hsv[..., 1] < 70)).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bright)
    if n <= 1:
        return None
    large = [k for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] > 0.05 * bright.size]
    if not large:
        return None
    m = np.isin(lab, large).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8))
    return cv2.dilate(m, np.ones((dilation_px, dilation_px), np.uint8)) * 255


def _point_to_line_distance(p, a, b) -> float:
    ab = np.subtract(b, a)
    n = np.hypot(*ab)
    return abs(ab[0] * (p[1] - a[1]) - ab[1] * (p[0] - a[0])) / n if n > 0 else float(np.hypot(*np.subtract(p, a)))


def check_distribution(world, collinearity_tolerance_m: float = 0.5, area_min_m2: float = 25.0) -> dict:
    """Check for a well-spread subset of four points with no nearly collinear triple and sufficient convex hull area."""
    w = np.asarray(world, dtype=np.float64).reshape(-1, 2)
    if len(w) < 4:
        raise ValueError(f"A homography needs at least four fitting correspondences. Found {len(w)}.")

    def collinear(i, j, k):
        return min(_point_to_line_distance(w[k], w[i], w[j]), _point_to_line_distance(w[i], w[j], w[k]),
                   _point_to_line_distance(w[j], w[k], w[i])) < collinearity_tolerance_m

    collinear_triples = [t for t in itertools.combinations(range(len(w)), 3) if collinear(*t)]
    usable = next((q for q in itertools.combinations(range(len(w)), 4)
                  if not any(collinear(*t) for t in itertools.combinations(q, 3))), None)
    if usable is None:
        raise ValueError("Degenerate configuration: no four correspondences without a collinear triple.")
    area = float(cv2.contourArea(cv2.convexHull(w.astype(np.float32))))
    if area < area_min_m2:
        raise ValueError(f"Poorly distributed points: convex hull area {area:.1f} m² < {area_min_m2} m².")
    return {"n": len(w), "hull_area_m2": round(area, 2), "collinear_triples": len(collinear_triples),
            "nondegenerate_subset": list(usable)}


def _refine_with_lines(H0, img, w, lines):
    """Refine the homography in meters using inlier points and point-on-line constraints."""
    from scipy.optimize import least_squares

    def residuals(h):
        H = np.append(h, 1.0).reshape(3, 3)
        r = [(project(H, img) - w).ravel()]
        if lines:
            p = project(H, [[l["u"], l["v"]] for l in lines])
            r.append(np.array([p[i, 0 if l["kind"] == "line_x" else 1] - l["value"] for i, l in enumerate(lines)]))
        return np.concatenate(r)

    H0 = H0 / H0[2, 2]
    sol = least_squares(residuals, H0.ravel()[:8], method="lm")
    return np.append(sol.x, 1.0).reshape(3, 3)


def estimate_homography(image, world, ransac_threshold_m: float = 0.5, lines: list | None = None) -> dict:
    """Estimate the image-to-rink homography. With more than four points, RANSAC measures reprojection errors in destination meters. Optional known x/y lines refine the fit by least squares."""
    img = np.asarray(image, dtype=np.float64).reshape(-1, 2)
    w = np.asarray(world, dtype=np.float64).reshape(-1, 2)
    dist = check_distribution(w)
    if len(img) == 4:
        H, mask = cv2.findHomography(img, w, 0)
        method = "exact_four_point_fit"
    else:
        H, mask = cv2.findHomography(img, w, cv2.RANSAC, ransacReprojThreshold=ransac_threshold_m,
                                     maxIters=5000, confidence=0.999)
        method = f"RANSAC (threshold {ransac_threshold_m} m)"
    if H is None:
        raise ValueError("OpenCV could not fit a homography to these correspondences.")
    inl = mask.ravel().astype(bool)
    if inl.sum() < 4:
        raise ValueError("RANSAC retained fewer than four inliers.")
    if inl.sum() > 4 and not inl.all():
        # Refit using only the inliers.
        H, _ = cv2.findHomography(img[inl], w[inl], 0)
    line_residuals = []
    if lines:
        H = _refine_with_lines(H, img[inl], w[inl], lines)
        method += f" + refinement with {len(lines)} line constraints"
        p = project(H, [[l["u"], l["v"]] for l in lines])
        line_residuals = [float(abs(p[i, 0 if l["kind"] == "line_x" else 1] - l["value"])) for i, l in enumerate(lines)]
    H = H / H[2, 2]
    res = np.linalg.norm(project(H, img) - w, axis=1)
    return {"H": H, "inliers": inl, "residuals_m": res, "line_residuals_m": line_residuals, "method": method,
            "distribution": dist, "rmse_inliers_m": float(np.sqrt(np.mean(np.r_[res[inl], line_residuals] ** 2)))}


def held_out_error(H: np.ndarray, ref: dict) -> float:
    """Evaluate a held-out reference in meters using Euclidean, axis, or radial error as appropriate."""
    x, y = project(H, [[ref["u"], ref["v"]]])[0]
    kind = ref.get("kind", "point")
    if kind == "point":
        return distance_m(x, y, ref["x_m"], ref["y_m"])
    if kind == "line_x":
        return abs(x - ref["x_m"])
    if kind == "line_y":
        return abs(y - ref["y_m"])
    if kind == "circle":
        return abs(distance_m(x, y, ref["cx_m"], ref["cy_m"]) - ref["r_m"])
    raise ValueError(f"Unknown reference type: {kind}")


# --------------------------------------------------------------------------------------------
# Camera motion between frames.
# --------------------------------------------------------------------------------------------

def background_mask(shape, boxes, excluded_regions, margin: int = 10) -> np.ndarray:
    """Exclude padded detection boxes and broadcast graphics from the camera tracking mask."""
    h, w = shape[:2]
    m = np.full((h, w), 255, np.uint8)
    for x1, y1, x2, y2 in excluded_regions:
        m[int(y1):int(y2), int(x1):int(x2)] = 0
    for x1, y1, x2, y2 in boxes:
        m[max(0, int(y1) - margin):min(h, int(y2) + margin), max(0, int(x1) - margin):min(w, int(x2) + margin)] = 0
    return m


def camera_motion(previous_gray, gray, previous_mask, max_points: int = 1000) -> dict:
    """Estimate the current-to-previous frame homography from static ice and board features during camera pans and zooms."""
    p0 = cv2.goodFeaturesToTrack(previous_gray, max_points, 0.01, 10, mask=previous_mask, blockSize=7)
    if p0 is None or len(p0) < 8:
        return {"M": None, "n": 0, "inliers": 0, "ratio": 0.0, "residual_px": float("nan")}
    p1, st, _ = cv2.calcOpticalFlowPyrLK(previous_gray, gray, p0, None, winSize=(21, 21), maxLevel=3)
    # Reject unstable tracks using a forward-backward consistency check.
    p0r, st2, _ = cv2.calcOpticalFlowPyrLK(gray, previous_gray, p1, None, winSize=(21, 21), maxLevel=3)
    ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(p0 - p0r, axis=2).ravel() < 1.0)
    if ok.sum() < 8:
        return {"M": None, "n": int(ok.sum()), "inliers": 0, "ratio": 0.0, "residual_px": float("nan")}
    a, b = p1[ok].reshape(-1, 2), p0[ok].reshape(-1, 2)
    M, mask = cv2.findHomography(a, b, cv2.RANSAC, 1.5, maxIters=3000, confidence=0.999)
    if M is None:
        return {"M": None, "n": int(ok.sum()), "inliers": 0, "ratio": 0.0, "residual_px": float("nan")}
    inl = mask.ravel().astype(bool)
    res = np.linalg.norm(project(M, a[inl]) - b[inl], axis=1)
    return {"M": M, "n": int(ok.sum()), "inliers": int(inl.sum()), "ratio": float(inl.mean()),
            "residual_px": float(np.median(res))}


def propagate(keyframe_H: np.ndarray, motions: dict, k: int, t: int) -> np.ndarray:
    """Propagate a keyframe calibration using current-to-previous frame transforms, inverting them when moving back in time."""
    A = np.eye(3)
    if t > k:
        for i in range(t, k, -1):
            A = motions[i] @ A
    elif t < k:
        for i in range(t + 1, k + 1):
            A = np.linalg.inv(motions[i]) @ A
    H = keyframe_H @ A
    return H / H[2, 2]


def painted_line_mask(img_bgr) -> np.ndarray:
    """Detect painted markings from local darkness or red/blue color contrast."""
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.int16)
    background = cv2.medianBlur(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), 21).astype(np.int16)
    b, gg, r = [img_bgr[..., i].astype(np.int16) for i in range(3)]
    bright = background > 140  # Restrict the search to light ice and boards.
    return bright & (((background - g) > 6) | ((b - r) > 15) | ((r - np.maximum(gg, b)) > 8))


def alignment_score(img_bgr, H: np.ndarray, polylines, boxes, step_m: float = 0.3,
                          radius_px: int = 3) -> dict:
    """Score projected rink lines by the fraction of samples on painted pixels. Ignore off-screen points and detections."""
    h, w = img_bgr.shape[:2]
    painted = painted_line_mask(img_bgr)
    painted = cv2.dilate(painted.astype(np.uint8), np.ones((2 * radius_px + 1, 2 * radius_px + 1), np.uint8)) > 0
    occupied = np.zeros((h, w), bool)
    for x1, y1, x2, y2 in boxes:
        occupied[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)] = True
    total = hits = 0
    for color, pl in polylines:
        if color == "boards":
            continue
        segment = []
        for a, b in zip(pl[:-1], pl[1:]):
            n = max(1, int(np.hypot(*(b - a)) / step_m))
            segment.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
        pts = rink_to_image(H, np.vstack(segment))
        ok = np.isfinite(pts).all(1)
        pts = pts[ok]
        u, v = pts[:, 0].round().astype(int), pts[:, 1].round().astype(int)
        inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        u, v = u[inside], v[inside]
        available = ~occupied[v, u]
        u, v = u[available], v[available]
        total += len(u)
        hits += int(painted[v, u].sum())
    return {"samples": total, "score": hits / total if total else float("nan")}

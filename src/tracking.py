"""Track saved detections with Hungarian assignment. Compensate for camera motion and recent image velocity. Start fresh tracks at shot boundaries."""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.homography import project

GROUP = {"player": "skater", "goalie": "skater", "referee": "referee"}


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of N and M boxes in xyxy format."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda c: (c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def skater_nms(dets: list[dict], threshold: float = 0.7) -> list[dict]:
    """Suppress overlapping player and goalie detections of the same skater, keeping the higher confidence."""
    dets = sorted(dets, key=lambda d: -d["conf"])
    keep = []
    for d in dets:
        if all(GROUP[d["object_class"]] != GROUP[k["object_class"]] or
               iou(np.array([d["box"]]), np.array([k["box"]]))[0, 0] < threshold for k in keep):
            keep.append(d)
    return keep


def move_box(box, A: np.ndarray) -> np.ndarray:
    """Transform all four box corners using the image homography."""
    x1, y1, x2, y2 = box
    p = project(A, [[x1, y1], [x2, y1], [x1, y2], [x2, y2]])
    if not np.isfinite(p).all():
        return np.asarray(box, float)
    return np.array([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()])


@dataclass
class Track:
    id: int
    group: str
    box: np.ndarray
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    missed: int = 0
    votes: dict = field(default_factory=dict)


def track_skaters(frames: list[int], detections: dict[int, list[dict]], motions: dict, cuts: set[int],
           iou_min: float = 0.2, max_missed: int = 15, new_track_confidence: float = 0.35) -> tuple[list[dict], dict]:
    """Return observed rows and final roles. Each detection has a class, confidence and box in original pixels. Motion at time t maps frame t to t-1."""
    active_tracks: list[Track] = []
    next_id = 1
    rows, votes = [], {}
    for t in frames:
        if t in cuts:
            active_tracks = []
        M = motions.get(t)
        A = np.linalg.inv(M) if M is not None else np.eye(3)  # Previous to current frame.
        for tr in active_tracks:
            c = move_box(tr.box, A)
            tr.box = c + np.r_[tr.vel, tr.vel]
        dets = skater_nms([d for d in detections.get(t, []) if d["object_class"] in GROUP])
        assigned_detections, assigned_tracks = set(), set()
        for group in ("skater", "referee"):
            ti = [i for i, tr in enumerate(active_tracks) if tr.group == group]
            di = [j for j, d in enumerate(dets) if GROUP[d["object_class"]] == group]
            if not ti or not di:
                continue
            m = iou(np.array([active_tracks[i].box for i in ti]), np.array([dets[j]["box"] for j in di]))
            # For rapid movement, compare centers relative to box height.
            ct = np.array([[(active_tracks[i].box[0] + active_tracks[i].box[2]) / 2, active_tracks[i].box[3]] for i in ti])
            cd = np.array([[(dets[j]["box"][0] + dets[j]["box"][2]) / 2, dets[j]["box"][3]] for j in di])
            heights = np.array([max(1.0, active_tracks[i].box[3] - active_tracks[i].box[1]) for i in ti])
            dn = np.linalg.norm(ct[:, None] - cd[None], axis=2) / heights[:, None]
            cost = np.where(m >= iou_min, 1 - m, np.where(dn < 0.35, 1.0 + dn, 9.0))
            r, c = linear_sum_assignment(cost)
            for a, b in zip(r, c):
                if cost[a, b] < 9.0:
                    tr, d = active_tracks[ti[a]], dets[di[b]]
                    new_box = np.asarray(d["box"], float)
                    center = lambda k: np.array([(k[0] + k[2]) / 2, (k[1] + k[3]) / 2])
                    tr.vel = 0.5 * tr.vel + 0.5 * (center(new_box) - center(tr.box - np.r_[tr.vel, tr.vel]))
                    tr.box, tr.missed = new_box, 0
                    tr.votes[d["object_class"]] = tr.votes.get(d["object_class"], 0) + d["conf"]
                    assigned_tracks.add(ti[a])
                    assigned_detections.add(di[b])
                    rows.append({"frame_id": t, "track_id": tr.id, "object_class": d["object_class"], "conf": d["conf"],
                                  "x1": new_box[0], "y1": new_box[1], "x2": new_box[2], "y2": new_box[3]})
        for i, tr in enumerate(active_tracks):
            if i not in assigned_tracks:
                tr.missed += 1
                tr.vel *= 0.5
        active_tracks = [tr for tr in active_tracks if tr.missed <= max_missed]
        for j, d in enumerate(dets):
            if j not in assigned_detections and d["conf"] >= new_track_confidence:
                tr = Track(next_id, GROUP[d["object_class"]], np.asarray(d["box"], float), votes={d["object_class"]: d["conf"]})
                next_id += 1
                active_tracks.append(tr)
                rows.append({"frame_id": t, "track_id": tr.id, "object_class": d["object_class"], "conf": d["conf"],
                              "x1": d["box"][0], "y1": d["box"][1], "x2": d["box"][2], "y2": d["box"][3]})
        for tr in active_tracks:
            votes[tr.id] = tr.votes
    roles = {}
    for f in rows:
        roles.setdefault(f["track_id"], {})
    for tid in roles:
        v = votes.get(tid, {})
        roles[tid] = max(v, key=v.get) if v else "player"
    return rows, roles

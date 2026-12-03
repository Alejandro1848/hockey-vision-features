"""Rink dimensions and markings in meters. The origin is center ice. Positive x points toward the right end in the main camera view and positive y toward the far boards."""
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from src.legacy_data import translate_record

FOOT_IN_METERS = 0.3048
RINK_CONFIG = Path(__file__).resolve().parents[1] / "config" / "nhl_rink.json"


@dataclass(frozen=True)
class Rink:
    length: float          # m
    width: float          # m
    corner_radius: float
    goal_line: float      # Absolute x of each goal line.
    blue_line: float     # Absolute x of each blue line's center.
    circle_radius: float
    zone_spot_x: float
    faceoff_y: float
    neutral_spot_x: float
    crease_radius: float
    hash_spacing: float
    hash_length: float
    post_y: float        # Absolute y of each goalpost center.
    statuses: dict         # Dimension name and its verification status.

    @property
    def half_length(self) -> float:
        return self.length / 2

    @property
    def half_width(self) -> float:
        return self.width / 2

    def boards_y_at(self, x: float) -> float:
        """Absolute board y at x, including the rounded corners."""
        cx = self.half_length - self.corner_radius
        if abs(x) <= cx:
            return self.half_width
        dx = abs(x) - cx
        if dx > self.corner_radius:
            return float("nan")
        return self.half_width - self.corner_radius + math.sqrt(self.corner_radius ** 2 - dx ** 2)

    def landmarks(self) -> dict[str, tuple[float, float]]:
        """Identifiable ice markings in rink coordinates (meters)."""
        m = {"center": (0.0, 0.0)}
        b = self.half_width
        for s_y, side in ((1, "far"), (-1, "near")):
            m[f"center_line_boards_{side}"] = (0.0, s_y * b)
            m[f"center_circle_edge_{side}"] = (0.0, s_y * self.circle_radius)
            for s_x, end in ((-1, "left"), (1, "right")):
                m[f"blue_line_{end}_boards_{side}"] = (s_x * self.blue_line, s_y * b)
                m[f"neutral_spot_{end}_{side}"] = (s_x * self.neutral_spot_x, s_y * self.faceoff_y)
                m[f"zone_spot_{end}_{side}"] = (s_x * self.zone_spot_x, s_y * self.faceoff_y)
                # Midpoint of the hash marks on each side of a faceoff circle.
                m[f"hash_{end}_{side}_outer"] = (s_x * self.zone_spot_x,
                                                         s_y * (self.faceoff_y + self.circle_radius))
                m[f"hash_{end}_{side}_inner"] = (s_x * self.zone_spot_x,
                                                         s_y * (self.faceoff_y - self.circle_radius))
                m[f"goal_line_{end}_boards_{side}"] = (s_x * self.goal_line, s_y * self.boards_y_at(self.goal_line))
        for s_x, end in ((-1, "left"), (1, "right")):
            m[f"crease_tip_{end}"] = (s_x * (self.goal_line - self.crease_radius), 0.0)
            for s_y, side in ((1, "far"), (-1, "near")):
                m[f"goalpost_{end}_{side}"] = (s_x * self.goal_line, s_y * self.post_y)
        return m

    def landmark_status(self, name: str) -> str:
        """Return the verification status of the dimension that determines this landmark."""
        if name.startswith("blue_line_"):
            return self.statuses.get("blue_line_from_center", "assumed")
        if name.startswith("neutral_spot_"):
            return self.statuses.get("neutral_spots_from_center", "assumed")
        if name.startswith("goalpost_"):
            return self.statuses.get("post_from_axis", "assumed")
        return "verified"

    def polylines(self, step: float = 0.25) -> list[tuple[str, np.ndarray]]:
        """Rink lines as N-by-2 polylines in meters, grouped by drawing color."""
        L, B, R = self.half_length, self.half_width, self.corner_radius
        out = []
        # Rink boundary with rounded corners.
        pts = []
        for cx, cy, a0 in ((L - R, B - R, 0), (-(L - R), B - R, 90), (-(L - R), -(B - R), 180), (L - R, -(B - R), 270)):
            for a in np.arange(a0, a0 + 90 + 1e-9, 5):
                pts.append((cx + R * math.cos(math.radians(a)), cy + R * math.sin(math.radians(a))))
        pts.append(pts[0])
        out.append(("boards", np.array(pts)))
        out.append(("red", np.array([[0, -B], [0, B]])))
        for s in (-1, 1):
            out.append(("blue", np.array([[s * self.blue_line, -B], [s * self.blue_line, B]])))
            yg = self.boards_y_at(self.goal_line)
            out.append(("red", np.array([[s * self.goal_line, -yg], [s * self.goal_line, yg]])))
            # Six-foot semicircular goal crease facing center ice.
            a = np.linspace(-90, 90, 37)
            out.append(("area", np.column_stack([s * (self.goal_line - self.crease_radius * np.cos(np.radians(a))),
                                                 self.crease_radius * np.sin(np.radians(a))])))
        a = np.linspace(0, 360, 73)
        circ = lambda cx, cy: np.column_stack([cx + self.circle_radius * np.cos(np.radians(a)),
                                               cy + self.circle_radius * np.sin(np.radians(a))])
        out.append(("blue", circ(0, 0)))
        for sx in (-1, 1):
            for sy in (-1, 1):
                cx, cy = sx * self.zone_spot_x, sy * self.faceoff_y
                out.append(("red", circ(cx, cy)))
                h = self.hash_spacing / 2
                for dy in (self.circle_radius, -self.circle_radius):
                    for dx in (-h, h):
                        y0 = cy + dy
                        out.append(("red", np.array([[cx + dx, y0], [cx + dx, y0 + np.sign(dy) * self.hash_length]])))
        return out

    def faceoff_spots(self) -> list[tuple[float, float]]:
        p = [(0.0, 0.0)]
        for sx in (-1, 1):
            for sy in (-1, 1):
                p += [(sx * self.zone_spot_x, sy * self.faceoff_y), (sx * self.neutral_spot_x, sy * self.faceoff_y)]
        return p

    def contains(self, x: float, y: float, margin: float = 0.0) -> bool:
        if abs(x) > self.half_length + margin:
            return False
        yb = self.boards_y_at(min(abs(x), self.half_length))
        return abs(y) <= (yb if not math.isnan(yb) else 0) + margin


def load_rink(path: Path = RINK_CONFIG) -> Rink:
    d = translate_record(json.loads(Path(path).read_text(encoding="utf-8")))
    dim = d["dimensions"]
    f = FOOT_IN_METERS if d.get("input_unit", "feet") == "feet" else 1.0
    v = lambda k: float(dim[k]["value"]) * f
    return Rink(length=v("length"), width=v("width"), corner_radius=v("corner_radius"),
                 goal_line=v("length") / 2 - v("goal_line_from_end"), blue_line=v("blue_line_from_center"),
                 circle_radius=v("circle_radius"),
                 zone_spot_x=v("length") / 2 - v("goal_line_from_end") - v("zone_spot_from_goal_line"),
                 faceoff_y=v("faceoff_spot_from_axis"), neutral_spot_x=v("neutral_spots_from_center"),
                 crease_radius=v("crease_radius"), hash_spacing=v("hash_spacing"), hash_length=v("hash_length"),
                 post_y=v("post_from_axis"), statuses={k: e["state"] for k, e in dim.items()})

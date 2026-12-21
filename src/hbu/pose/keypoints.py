"""COCO-17 keypoint layout and per-frame body geometry (torso angle, body centre, body points)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from hbu.schemas import BBox

NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 11, 12, 13, 14, 15, 16
N_KEYPOINTS = 17

SKELETON_EDGES = [
    (L_SHOULDER, R_SHOULDER), (L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST), (R_SHOULDER, R_ELBOW),
    (R_ELBOW, R_WRIST), (L_SHOULDER, L_HIP), (R_SHOULDER, R_HIP), (L_HIP, R_HIP), (L_HIP, L_KNEE),
    (L_KNEE, L_ANKLE), (R_HIP, R_KNEE), (R_KNEE, R_ANKLE), (NOSE, L_EYE), (NOSE, R_EYE),
    (L_EYE, L_EAR), (R_EYE, R_EAR),
]  # fmt: skip

Point = tuple[float, float]


@dataclass
class BodyGeometry:
    """Geometry of one person in one frame (image pixels, y grows downward)."""

    valid: bool = False
    torso_deg: float = 0.0  # angle of hips->shoulders from vertical: 0 upright, 90 horizontal, 180 head down
    centre: Point = (0.0, 0.0)  # mean of the visible shoulders and hips
    extent_px: float = 0.0  # vertical extent of the visible body (reference height when standing)
    head: Point | None = None
    chest: Point | None = None
    hips: list[Point] = field(default_factory=list)
    wrists: list[Point] = field(default_factory=list)
    from_box: bool = False  # torso keypoints missing: estimated from the person box


def _mean(points: list[Point]) -> Point | None:
    if not points:
        return None
    return (sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points))


def body_geometry(kps: np.ndarray | None, bbox: BBox | None, min_conf: float = 0.3) -> BodyGeometry:
    """Torso angle, body centre and the body points used by the fall monitor.

    Falls back to the person box (wide box = lying) when the shoulders or hips are not visible.
    """
    pts: dict[int, Point] = {}
    if kps is not None and len(kps) >= N_KEYPOINTS:
        k = np.asarray(kps, dtype=float)
        conf = k[:, 2] if k.shape[1] > 2 else np.ones(len(k))
        pts = {i: (float(k[i, 0]), float(k[i, 1])) for i in range(N_KEYPOINTS) if conf[i] >= min_conf}
    shoulders = [pts[i] for i in (L_SHOULDER, R_SHOULDER) if i in pts]
    hips = [pts[i] for i in (L_HIP, R_HIP) if i in pts]
    sh, hp = _mean(shoulders), _mean(hips)
    if sh is not None and hp is not None:
        dx, dy = sh[0] - hp[0], sh[1] - hp[1]
        torso = math.degrees(math.atan2(abs(dx), -dy))  # 0 when the shoulders are straight above the hips
        ys = [p[1] for p in pts.values()]
        head = _mean([pts[i] for i in (NOSE, L_EAR, R_EAR) if i in pts])
        return BodyGeometry(
            valid=True,
            torso_deg=torso,
            centre=_mean(shoulders + hips),  # type: ignore[arg-type]
            extent_px=max(ys) - min(ys),
            head=head,
            chest=(sh[0] + 0.3 * (hp[0] - sh[0]), sh[1] + 0.3 * (hp[1] - sh[1])),
            hips=hips,
            wrists=[pts[i] for i in (L_WRIST, R_WRIST) if i in pts],
        )
    if bbox is None:
        return BodyGeometry()
    return BodyGeometry(
        valid=True,
        torso_deg=90.0 if bbox.width > 1.3 * bbox.height else 0.0,
        centre=bbox.center,
        extent_px=bbox.height,
        from_box=True,
    )


def keypoint_bbox(kps: np.ndarray, min_conf: float = 0.3) -> BBox | None:
    k = np.asarray(kps, dtype=float)
    vis = k[k[:, 2] >= min_conf] if k.shape[1] > 2 else k
    if len(vis) == 0:
        return None
    return BBox(float(vis[:, 0].min()), float(vis[:, 1].min()), float(vis[:, 0].max()), float(vis[:, 1].max()))


# ---------------------------------------------------------------------- Step 11: posture quality
BODY_PARTS = {"head": (0, 1, 2, 3, 4), "arms": (7, 8, 9, 10), "hips": (L_HIP, R_HIP), "legs": (L_KNEE, R_KNEE)}


def missing_parts(kps: np.ndarray | None, min_conf: float = 0.3) -> list[str]:
    """Body parts with no visible key point (stated, not guessed)."""
    if kps is None:
        return list(BODY_PARTS)
    k = np.asarray(kps)
    return [name for name, idx in BODY_PARTS.items() if not any(k[i, 2] >= min_conf for i in idx)]


def visibility_text(missing: list[str]) -> str:
    """'' for a fully visible body, else e.g. 'partly visible: legs not visible'."""
    if not missing:
        return ""
    if len(missing) == len(BODY_PARTS):
        return "not visible"
    return "partly visible: " + " and ".join(missing) + " not visible"


class KeypointSmoother:
    """Exponential smoothing of each person's key points (``alpha`` = weight of the new frame; 1 = off).
    Used for the skeleton drawing and the body actions only; the fall logic keeps the raw key points.
    A point that jumps more than ``reset_jump`` body heights, or was not visible before, is taken as is,
    so fast movements (a fall) are never smoothed away."""

    def __init__(self, alpha: float = 0.5, reset_jump: float = 0.3, min_conf: float = 0.3) -> None:
        self.alpha, self.reset_jump, self.min_conf = alpha, reset_jump, min_conf
        self.prev: dict[int, np.ndarray] = {}

    def smooth(self, persons: list) -> list:
        from dataclasses import replace

        out, seen = [], set()
        for p in persons:
            if p.pose is None or self.alpha >= 1.0:
                out.append(p)
                continue
            seen.add(p.track_id)
            new = np.asarray(p.pose, float).copy()
            old = self.prev.get(p.track_id)
            if old is not None:
                size = max(p.bbox.height, 1.0)
                ok = (new[:, 2] >= self.min_conf) & (old[:, 2] >= self.min_conf)
                ok &= np.linalg.norm(new[:, :2] - old[:, :2], axis=1) <= self.reset_jump * size
                new[ok, :2] = self.alpha * new[ok, :2] + (1 - self.alpha) * old[ok, :2]
            self.prev[p.track_id] = new
            out.append(replace(p, pose=new))
        for tid in [t for t in self.prev if t not in seen]:
            del self.prev[tid]
        return out

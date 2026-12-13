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

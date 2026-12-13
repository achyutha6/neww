"""Generate 21-point hand landmarks (MediaPipe layout) for a given pose.

Coordinates are built in a local hand frame: ``u`` across the palm (thumb side
negative for a right hand) and ``v`` along the fingers, in units of the palm
size ``s`` (wrist to middle-finger MCP). The frame is then rotated so the
fingers point in direction ``angle`` (0 = up, -90 = left, 90 = right, 180 = down).
"""

from __future__ import annotations

import math

import numpy as np

# (u, v) of wrist and the four finger MCP joints.
_WRIST = (0.0, 0.0)
_MCP = {"index": (-0.30, 0.95), "middle": (-0.10, 1.00), "ring": (0.10, 0.95), "pinky": (0.30, 0.85)}
_FINGER_BASE = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}
# Offsets from the palm center to the wrist along v (palm center ~ mean of wrist and MCPs).
PALM_CENTER_V = 0.75


def _finger(mcp: tuple[float, float], extended: bool) -> list[tuple[float, float]]:
    u, v = mcp
    if extended:
        return [(u, v + 0.45), (u, v + 0.75), (u, v + 1.0)]
    # Curled: the PIP rises a little, DIP and tip fold back toward the palm.
    return [(u, v + 0.28), (u, v + 0.05), (u, v - 0.20)]


def local_landmarks(pose: str) -> np.ndarray:
    """Return (21, 2) local (u, v) landmarks for ``pose`` in palm-size units."""
    pts: list[tuple[float, float]] = [(0.0, 0.0)] * 21
    pts[0] = _WRIST
    extended = {
        "open": {"index": True, "middle": True, "ring": True, "pinky": True},
        "fist": {"index": False, "middle": False, "ring": False, "pinky": False},
        "point": {"index": True, "middle": False, "ring": False, "pinky": False},
        "pinch": {"index": False, "middle": False, "ring": False, "pinky": False},
    }.get(pose, {"index": True, "middle": True, "ring": True, "pinky": True})
    for name, base in _FINGER_BASE.items():
        mcp = _MCP[name]
        pts[base] = mcp
        joints = _finger(mcp, extended[name])
        if pose == "pinch" and name == "index":
            joints = [(-0.33, 1.35), (-0.42, 1.30), (-0.50, 1.20)]
        for k, j in enumerate(joints):
            pts[base + 1 + k] = j
    # Thumb: CMC, MCP, IP, TIP.
    if pose in ("open", "point"):
        thumb = [(-0.35, 0.25), (-0.60, 0.45), (-0.80, 0.60), (-0.95, 0.75)]
    elif pose == "pinch":
        thumb = [(-0.35, 0.25), (-0.60, 0.55), (-0.62, 0.90), (-0.55, 1.12)]
    else:  # fist: thumb folded across the curled fingers
        thumb = [(-0.35, 0.25), (-0.50, 0.45), (-0.35, 0.60), (-0.15, 0.62)]
    for k, t in enumerate(thumb):
        pts[1 + k] = t
    return np.array(pts, dtype=float)


def pinch_point_offset(palm_size: float) -> float:
    """Distance from palm center to the pinch point along the finger direction."""
    tip_v = (1.12 + 1.20) / 2.0
    return (tip_v - PALM_CENTER_V) * palm_size


def make_hand(
    palm_center: tuple[float, float],
    pose: str,
    palm_size: float,
    angle_deg: float,
    side: str = "right",
    rng: np.random.Generator | None = None,
    jitter_px: float = 0.0,
) -> np.ndarray:
    """Build (21, 3) image-space landmarks for a hand."""
    loc = local_landmarks(pose)
    if side == "left":
        loc[:, 0] *= -1.0
    a = math.radians(angle_deg)
    d = np.array([math.sin(a), -math.cos(a)])  # finger direction
    p = np.array([math.cos(a), math.sin(a)])  # across the palm
    wrist = np.asarray(palm_center, dtype=float) - PALM_CENTER_V * palm_size * d
    xy = wrist + palm_size * (loc[:, :1] * p + loc[:, 1:2] * d)
    if rng is not None and jitter_px > 0:
        xy = xy + rng.normal(0.0, jitter_px, xy.shape)
    z = np.zeros((21, 1))
    return np.hstack([xy, z])

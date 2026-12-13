"""Gesture cancel: both arms raised (or waving above the head) for about 2 s means "I am OK".

Works standing and lying: each wrist must be clearly above its own shoulder in the image
(by ``margin`` x the body's size) and above the nose.
"""

from __future__ import annotations

import numpy as np

from hbu.pose.keypoints import L_SHOULDER, L_WRIST, NOSE, R_SHOULDER, R_WRIST


def arms_raised(kps: np.ndarray | None, margin: float = 0.15, min_conf: float = 0.3) -> bool:
    if kps is None or len(kps) < 17:
        return False
    k = np.asarray(kps, dtype=float)
    ok = k[:, 2] >= min_conf
    if not all(ok[i] for i in (L_WRIST, R_WRIST, L_SHOULDER, R_SHOULDER)):
        return False
    vis = k[ok, :2]
    size = float(max(np.ptp(vis[:, 0]), np.ptp(vis[:, 1])))
    for wrist, shoulder in ((L_WRIST, L_SHOULDER), (R_WRIST, R_SHOULDER)):
        y = k[wrist, 1]
        if y >= k[shoulder, 1] - margin * size or (ok[NOSE] and y >= k[NOSE, 1]):
            return False
    return True


class HoldDetector:
    """Fires once when a condition has held for ``hold_s`` seconds (real time); dropouts
    shorter than ``grace_s`` (a missed keypoint) do not restart the count."""

    def __init__(self, hold_s: float = 2.0, grace_s: float = 0.5) -> None:
        self.hold_s, self.grace_s = hold_s, grace_s
        self.since: float | None = None
        self.last_true: float | None = None
        self.fired = False

    def update(self, t: float, condition: bool) -> bool:
        if not condition:
            if self.last_true is None or t - self.last_true > self.grace_s:
                self.since, self.last_true, self.fired = None, None, False
            return False
        self.last_true = t
        if self.since is None:
            self.since = t
        if not self.fired and t - self.since >= self.hold_s:
            self.fired = True
            return True
        return False

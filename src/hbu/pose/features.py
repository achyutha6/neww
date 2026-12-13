"""Time-based posture features for one person (timestamps in seconds of real time, any frame rate).

All distances are in *body heights* (the person's standing height in pixels), so the
features do not depend on the distance to the camera. The standing height and the upright
body-centre position are learned while the person stands; a fall can only be measured
relative to that reference.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from hbu.pose.keypoints import BodyGeometry, body_geometry
from hbu.schemas import BBox


@dataclass
class FeatureSettings:
    window_s: float = 1.5  # fall detection window (drop within this much time)
    drop_start_tolerance: float = 0.05  # body heights: still "at the top" (absorbs keypoint jitter)
    motion_interval_s: float = 1.0  # movement is measured over this interval (robust to jitter)
    history_s: float = 10.0
    upright_max_torso_deg: float = 30.0  # torso this close to vertical counts as standing for the reference
    reference_min_ratio: float = 0.85  # extent below this x reference = not standing tall (sitting, kneeling)
    reference_alpha: float = 0.2
    min_conf: float = 0.3


@dataclass
class PoseFeatures:
    t: float
    valid: bool
    geometry: BodyGeometry
    torso_deg: float = 0.0
    centre_drop: float = 0.0  # body heights below the upright body centre (0 standing, ~0.6 lying)
    window_drop: float = 0.0  # body heights dropped within the detection window
    drop_speed: float = 0.0  # body heights / s of that drop
    motion: float = 0.0  # fastest keypoint speed over the motion interval, body heights / s
    horizontal_speed: float = 0.0  # body centre, body heights / s over the motion interval
    ref_height: float = 0.0  # pixels
    has_reference: bool = False


@dataclass
class _Sample:
    t: float
    geo: BodyGeometry
    kps: np.ndarray | None
    drop: float


@dataclass
class PoseFeatureTracker:
    settings: FeatureSettings = field(default_factory=FeatureSettings)
    ref_height: float = 0.0
    upright_centre_y: float = 0.0
    history: deque = field(default_factory=deque)

    @property
    def has_reference(self) -> bool:
        return self.ref_height > 0

    def _update_reference(self, geo: BodyGeometry) -> None:
        s = self.settings
        if geo.from_box or geo.torso_deg > s.upright_max_torso_deg:
            return
        if not self.has_reference:
            self.ref_height, self.upright_centre_y = geo.extent_px, geo.centre[1]
            return
        if geo.extent_px < s.reference_min_ratio * self.ref_height:
            return  # upright torso but folded legs: sitting or kneeling
        a = 0.5 if geo.extent_px > self.ref_height else s.reference_alpha
        self.ref_height += a * (geo.extent_px - self.ref_height)
        self.upright_centre_y += a * (geo.centre[1] - self.upright_centre_y)

    def _sample_before(self, t: float, interval: float) -> _Sample | None:
        best = None
        for smp in self.history:
            if t - smp.t >= 0.5 * interval:
                best = smp  # the newest sample at least half an interval old
        return best

    def update(self, t: float, kps: np.ndarray | None, bbox: BBox | None) -> PoseFeatures:
        s = self.settings
        geo = body_geometry(kps, bbox, s.min_conf)
        if not geo.valid:
            return PoseFeatures(t, False, geo, ref_height=self.ref_height, has_reference=self.has_reference)
        self._update_reference(geo)
        ref = self.ref_height or max(geo.extent_px, 1.0)
        drop = (geo.centre[1] - self.upright_centre_y) / ref if self.has_reference else 0.0
        f = PoseFeatures(t, True, geo, geo.torso_deg, drop, ref_height=ref, has_reference=self.has_reference)
        window = [smp for smp in self.history if t - smp.t <= s.window_s]
        if window:
            highest = min(smp.drop for smp in window)
            f.window_drop = max(0.0, drop - highest)
            # the drop started at the last moment the body was still near its highest position
            start = [smp for smp in window if smp.drop <= highest + s.drop_start_tolerance][-1]
            if t > start.t:
                f.drop_speed = max(0.0, drop - start.drop) / (t - start.t)
        old = self._sample_before(t, s.motion_interval_s)
        if old is not None and t > old.t:
            dt = t - old.t
            f.horizontal_speed = abs(geo.centre[0] - old.geo.centre[0]) / dt / ref
            if kps is not None and old.kps is not None:
                a, b = np.asarray(kps, float), np.asarray(old.kps, float)
                both = (a[:, 2] >= s.min_conf) & (b[:, 2] >= s.min_conf)
                if both.any():
                    d = np.linalg.norm(a[both, :2] - b[both, :2], axis=1)
                    f.motion = float(d.max()) / dt / ref
            else:  # box-only person: movement of the box centre
                f.motion = math.dist(geo.centre, old.geo.centre) / dt / ref
        self.history.append(_Sample(t, geo, None if kps is None else np.asarray(kps, float), drop))
        while self.history and t - self.history[0].t > s.history_s:
            self.history.popleft()
        return f

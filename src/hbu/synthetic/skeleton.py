"""Synthetic COCO-17 skeleton sequences for the fall monitor (SYNTHETIC data, no video).

A simple 2-D body (front/side view, 640x480 image, y down) is posed by a few parameters and
moved between key poses over real time. Scenarios cover falls with and without recovery,
possible injury indicators, a cancel, leaving the view, and hard negatives that must not
raise an alarm (sitting, lying down on purpose, bending, kneeling, a stumble, walking out).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from hbu.pose.keypoints import (
    L_ANKLE,
    L_EAR,
    L_ELBOW,
    L_EYE,
    L_HIP,
    L_KNEE,
    L_SHOULDER,
    L_WRIST,
    NOSE,
    R_ANKLE,
    R_EAR,
    R_ELBOW,
    R_EYE,
    R_HIP,
    R_KNEE,
    R_SHOULDER,
    R_WRIST,
    keypoint_bbox,
)
from hbu.schemas import BBox

WIDTH, HEIGHT = 640, 480
TORSO, NECK, THIGH, SHIN, UPPER_ARM, FOREARM = 130.0, 40.0, 100.0, 100.0, 70.0, 65.0
SHOULDER_HALF, HIP_HALF = 35.0, 22.0


def _dir(angle_deg: float) -> np.ndarray:
    """Unit vector for an angle: 0 = up, 90 = right, 180 = down, 270 = left."""
    a = math.radians(angle_deg)
    return np.array([math.sin(a), -math.cos(a)])


@dataclass(frozen=True)
class BodyPose:
    hip: tuple[float, float] = (320.0, 250.0)
    torso: float = 0.0
    thigh: tuple[float, float] = (180.0, 180.0)
    shin: tuple[float, float] = (180.0, 180.0)
    arm: tuple[float, float] = (180.0, 180.0)
    forearm: tuple[float, float] = (180.0, 180.0)
    clutch: str | None = None  # "head" | "chest" | "hip": the right wrist is held there


POSES: dict[str, BodyPose] = {
    "stand": BodyPose(),
    "lie": BodyPose((230, 420), 90, (270, 270), (270, 270), (80, 100), (80, 100)),
    "sit_up_floor": BodyPose((250, 415), 15, (90, 90), (150, 150), (170, 190), (180, 180)),
    "crawl": BodyPose((280, 335), 90, (180, 180), (270, 270), (175, 185), (180, 180)),
    "sit_chair": BodyPose((320, 330), 5, (90, 90), (180, 180)),
    "sit_floor": BodyPose((320, 410), 5, (90, 90), (150, 150)),
    "bend": BodyPose((320, 250), 100),
    "kneel": BodyPose((320, 345), 0, (180, 180), (270, 270)),
}


def keypoints(p: BodyPose, rng: np.random.Generator | None = None, jitter: float = 1.5) -> np.ndarray:
    """(17, 3) keypoints (x, y, confidence); points outside the image get confidence 0."""
    hip = np.array(p.hip, dtype=float)
    t_dir, perp = _dir(p.torso), _dir(p.torso + 90)
    sh_mid = hip + TORSO * t_dir
    nose = sh_mid + NECK * t_dir
    pts = np.zeros((17, 2))
    pts[NOSE] = nose
    pts[L_EYE], pts[R_EYE] = nose + 6 * t_dir - 8 * perp, nose + 6 * t_dir + 8 * perp
    pts[L_EAR], pts[R_EAR] = nose - 14 * perp, nose + 14 * perp
    pts[L_SHOULDER], pts[R_SHOULDER] = sh_mid - SHOULDER_HALF * perp, sh_mid + SHOULDER_HALF * perp
    pts[L_HIP], pts[R_HIP] = hip - HIP_HALF * perp, hip + HIP_HALF * perp
    for side, (sh, el, wr, hp, kn, an) in enumerate(
        [(L_SHOULDER, L_ELBOW, L_WRIST, L_HIP, L_KNEE, L_ANKLE), (R_SHOULDER, R_ELBOW, R_WRIST, R_HIP, R_KNEE, R_ANKLE)]
    ):
        pts[el] = pts[sh] + UPPER_ARM * _dir(p.arm[side])
        pts[wr] = pts[el] + FOREARM * _dir(p.forearm[side])
        pts[kn] = pts[hp] + THIGH * _dir(p.thigh[side])
        pts[an] = pts[kn] + SHIN * _dir(p.shin[side])
    if p.clutch:
        target = {"head": nose, "chest": sh_mid + 0.3 * (hip - sh_mid), "hip": pts[R_HIP]}[p.clutch]
        pts[R_WRIST] = target + np.array([4.0, 4.0])
        pts[R_ELBOW] = (pts[R_SHOULDER] + pts[R_WRIST]) / 2 + 25 * perp
    if rng is not None and jitter > 0:
        pts = pts + rng.normal(0, jitter, pts.shape)
    inside = (pts[:, 0] >= 0) & (pts[:, 0] < WIDTH) & (pts[:, 1] >= 0) & (pts[:, 1] < HEIGHT)
    return np.hstack([pts, np.where(inside, 0.9, 0.0)[:, None]])


def _lerp(a: BodyPose, b: BodyPose, u: float) -> BodyPose:
    def mix(x, y):
        return tuple(xi + (yi - xi) * u for xi, yi in zip(x, y, strict=True))

    return BodyPose(
        mix(a.hip, b.hip), a.torso + (b.torso - a.torso) * u, mix(a.thigh, b.thigh), mix(a.shin, b.shin),
        mix(a.arm, b.arm), mix(a.forearm, b.forearm), b.clutch if u >= 0.5 else a.clutch,
    )  # fmt: skip


@dataclass
class SkeletonFrame:
    t: float
    keypoints: np.ndarray | None  # None = nobody in view
    label: str  # scripted ground truth, e.g. "stand", "falling", "lie", "absent"

    @property
    def bbox(self) -> BBox | None:
        return None if self.keypoints is None else keypoint_bbox(self.keypoints)


class SkeletonScript:
    """Builds a timed sequence at ``fps`` frames per second (timestamps in seconds)."""

    def __init__(self, fps: float = 15.0, seed: int = 0, jitter: float = 1.5) -> None:
        self.fps = fps
        self.rng = np.random.default_rng(seed)
        self.jitter = jitter
        self.pose = POSES["stand"]
        self.t = 0.0
        self.frames: list[SkeletonFrame] = []

    def _emit(self, pose: BodyPose | None, label: str) -> None:
        kps = None
        if pose is not None:
            kps = keypoints(pose, self.rng, self.jitter)
            if (kps[:, 2] > 0).sum() < 5:  # out of view
                kps, label = None, "absent"
        self.frames.append(SkeletonFrame(round(self.t, 4), kps, label))
        self.t += 1.0 / self.fps

    def _steps(self, seconds: float) -> int:
        return max(1, int(round(seconds * self.fps)))

    def hold(self, seconds: float, label: str, wiggle: float = 0.0) -> SkeletonScript:
        """Stay in the current pose; ``wiggle`` (degrees) moves the arms and legs a little."""
        base = self.pose
        for _ in range(self._steps(seconds)):
            p = base
            if wiggle:
                w = wiggle * math.sin(2 * math.pi * self.t / 2.0)
                p = replace(base, arm=(base.arm[0] + w, base.arm[1] - w), thigh=(base.thigh[0] + w / 3, base.thigh[1]))
            self._emit(p, label)
        return self

    def to(self, pose: str | BodyPose, seconds: float, label: str) -> SkeletonScript:
        target = POSES[pose] if isinstance(pose, str) else pose
        start, n = self.pose, self._steps(seconds)
        for i in range(1, n + 1):
            u = 0.5 - 0.5 * math.cos(math.pi * i / n)
            self._emit(_lerp(start, target, u), label)
        self.pose = target
        return self

    def shift(self, dx: float, seconds: float, label: str) -> SkeletonScript:
        """Move the whole body sideways (walking, crawling) over ``seconds``."""
        x0, y0 = self.pose.hip
        n = self._steps(seconds)
        for i in range(1, n + 1):
            self._emit(replace(self.pose, hip=(x0 + dx * i / n, y0)), label)
        self.pose = replace(self.pose, hip=(x0 + dx, y0))
        return self

    def wave(self, seconds: float, label: str, both: bool = False) -> SkeletonScript:
        """Wave: the right arm raised (``both``: both arms straight up, e.g. lying on the floor),
        forearms swinging +-25 degrees at 1.5 Hz; the pose returns afterwards."""
        base = self.pose
        up = (0.0, 0.0) if both else (base.arm[0], 60.0)
        for _ in range(self._steps(seconds)):
            w = 25.0 * math.sin(2 * math.pi * 1.5 * self.t)
            fore = (w, -w) if both else (base.forearm[0], w)
            self._emit(replace(base, arm=up, forearm=fore), label)
        return self

    def reach(self, seconds: float, label: str, angle: float = 90.0) -> SkeletonScript:
        """Reach: the right arm moves out straight (upper arm and forearm at ``angle``: 90 = sideways at
        shoulder height, 30 = up to a shelf), stays still for ``seconds`` and returns."""
        base = self.pose
        out = replace(base, arm=(base.arm[0], angle), forearm=(base.forearm[0], angle))
        self.to(out, 0.6, "reaching").hold(seconds, label).to(base, 0.6, "reaching")
        return self

    def absent(self, seconds: float) -> SkeletonScript:
        for _ in range(self._steps(seconds)):
            self._emit(None, "absent")
        return self


FALL_SECONDS = 0.7
FALL_AT = 3.0  # every fall scenario stands for 3 s first, so the fall starts at t = 3.0 s


def _fallen(fps: float, seed: int) -> SkeletonScript:
    return SkeletonScript(fps, seed).hold(FALL_AT, "stand").to("lie", FALL_SECONDS, "falling")


def scenario(name: str, fps: float = 15.0, seed: int = 0) -> list[SkeletonFrame]:
    """A scripted sequence; see ``SCENARIOS`` for the names and what each must produce."""
    s = SkeletonScript(fps, seed)
    if name == "fall_still":
        s = _fallen(fps, seed).hold(75, "lie")
    elif name == "fall_moving":
        s = _fallen(fps, seed).hold(80, "lie", wiggle=25)
    elif name == "fall_recover":
        s = _fallen(fps, seed).hold(2, "lie", wiggle=25).to("sit_up_floor", 2, "rising").to("stand", 2, "rising")
        s.hold(8, "stand")
    elif name == "fall_recover_late":
        s = _fallen(fps, seed).hold(18, "lie", wiggle=25).to("sit_up_floor", 2, "rising").to("stand", 2, "rising")
        s.hold(8, "stand")
    elif name == "fall_recover_40":
        s = _fallen(fps, seed).hold(40, "lie", wiggle=25).to("sit_up_floor", 2, "rising").to("stand", 2, "rising")
        s.hold(8, "stand")
    elif name == "fall_wave_cancel":
        s = _fallen(fps, seed).hold(12, "lie", wiggle=25).wave(3, "wave", both=True).hold(30, "lie", wiggle=25)
    elif name == "fall_clutch_chest":
        s = _fallen(fps, seed).to(replace(POSES["lie"], clutch="chest"), 0.5, "lie").hold(40, "lie", wiggle=25)
    elif name == "sit_quick":
        s.hold(3, "stand").to("sit_chair", 0.6, "sitting").hold(20, "sit").to("stand", 1.0, "standing").hold(3, "stand")
    elif name == "wave":
        s.hold(2, "stand").wave(4, "wave").hold(2, "stand").to("sit_chair", 1.5, "sitting").hold(2, "sit")
        s.wave(3, "wave").hold(2, "sit")
    elif name == "walk":
        s.hold(2, "stand").shift(-200, 3, "walking").hold(2, "stand").shift(260, 4, "walking").hold(2, "stand")
    elif name == "fall_failed_rises":
        s = _fallen(fps, seed).hold(4, "lie", wiggle=25)
        for _ in range(2):
            s.to("sit_up_floor", 1.5, "rising").to("lie", 1.0, "lie").hold(2, "lie", wiggle=25)
        s.hold(40, "lie", wiggle=25)
    elif name == "fall_clutch_hip":
        s = _fallen(fps, seed).to(replace(POSES["lie"], clutch="hip"), 0.5, "lie").hold(40, "lie", wiggle=25)
    elif name == "fall_crawl":
        s = _fallen(fps, seed).hold(2, "lie", wiggle=25).to("crawl", 1.0, "crawl").shift(-250, 5, "crawl")
        s.to("lie", 1.0, "lie").hold(30, "lie", wiggle=25)
    elif name == "fall_leave":
        s = _fallen(fps, seed).hold(4, "lie", wiggle=25).to("crawl", 1.0, "crawl").shift(500, 4, "crawl")
        s.absent(70)
    elif name == "stumble":
        s.hold(3, "stand").to("crawl", 0.5, "stumble").to("stand", 0.8, "stumble").hold(10, "stand")
    elif name == "sit_chair":
        s.hold(3, "stand").to("sit_chair", 1.5, "sitting").hold(60, "sit").to("stand", 1.5, "standing").hold(3, "stand")
    elif name == "lie_down":
        s.hold(3, "stand").to("sit_floor", 2.0, "sitting down").to("lie", 3.0, "lying down").hold(80, "lie")
    elif name == "bend_pick_up":
        s.hold(3, "stand")
        for _ in range(3):
            s.to("bend", 1.0, "bending").hold(1.5, "bend").to("stand", 1.0, "standing").hold(2, "stand")
    elif name == "kneel":
        s.hold(3, "stand").to("kneel", 1.0, "kneeling").hold(30, "kneel").to("stand", 1.0, "standing").hold(3, "stand")
    elif name == "reach":
        s.hold(2, "stand").reach(2, "reach", angle=30).hold(2, "stand").reach(2, "reach", angle=90).hold(2, "stand")
        s.to("sit_chair", 1.5, "sitting").hold(2, "sit").reach(2, "reach", angle=100).hold(2, "sit")
    elif name == "leave_upright":
        s.hold(3, "stand").shift(450, 3, "walking").absent(30)
    else:
        raise ValueError(f"Unknown scenario {name!r}; choose from {list(SCENARIOS)}")
    return s.frames


# name -> what the fall monitor must do (checked by tests/test_fall.py)
SCENARIOS: dict[str, str] = {
    "fall_still": "alarm (no movement shortens the countdown)",
    "fall_moving": "check-in, pre-alarm, alarm",
    "fall_recover": "recovered before the check-in, no alarm",
    "fall_recover_late": "check-in, then recovered, no alarm",
    "fall_recover_40": "check-in and pre-alarm, recovered after 40 s, no alarm",
    "fall_wave_cancel": "check-in, cancelled by both arms raised (waving), no alarm",
    "fall_clutch_chest": "indicator: hand held to the chest (earlier alarm)",
    "sit_quick": "no alarm (sits down fast)",
    "wave": "no alarm (body action: waving, standing and sitting)",
    "walk": "no alarm (body action: walking)",
    "reach": "no alarm (body action: reaching, standing and sitting)",
    "fall_failed_rises": "alarm; brief rises do not reset the countdown",
    "fall_clutch_hip": "indicator: hand held to the hip",
    "fall_crawl": "indicator: crawling",
    "fall_leave": "person lost after the fall, alarm",
    "stumble": "no alarm (upright again before confirmation)",
    "sit_chair": "no alarm",
    "lie_down": "no alarm (deliberate, slow)",
    "bend_pick_up": "no alarm",
    "kneel": "no alarm",
    "leave_upright": "no alarm",
}

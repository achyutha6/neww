"""Motion features over a sliding window: speed, energy, stillness, path length, jerk,
periodicity (autocorrelation) and circularity, used e.g. to recognise stirring."""

from __future__ import annotations

from collections import deque

import numpy as np

from hbu.config import MotionCfg
from hbu.schemas import FrameContext, HandMotion, MotionSummary


def _detrend(x: np.ndarray) -> np.ndarray:
    t = np.arange(len(x), dtype=float)
    if len(x) < 3:
        return x - x.mean()
    a, b = np.polyfit(t, x, 1)
    return x - (a * t + b)


def autocorrelation(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Normalised autocorrelation r[k] for k = 0..max_lag (r[0] = 1)."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    denom = float(np.dot(x, x))
    n = len(x)
    out = np.zeros(max_lag + 1)
    if denom <= 1e-12:
        return out
    for k in range(min(max_lag, n - 1) + 1):
        out[k] = float(np.dot(x[: n - k], x[k:])) / denom
    return out


def periodicity_score(signal: np.ndarray, min_lag: int, max_lag: int) -> float:
    """Height of the first autocorrelation peak after the first zero crossing (0 if none).

    A linearly moving hand never crosses zero after detrending, so it scores 0;
    a stirring hand produces a clear peak at its period.
    """
    x = _detrend(np.asarray(signal, dtype=float))
    if len(x) < 2 * min_lag + 2:
        return 0.0
    r = autocorrelation(x, max_lag)
    neg = np.where(r[1:] < 0)[0]
    if len(neg) == 0:
        return 0.0
    start = max(min_lag, int(neg[0]) + 1)
    if start > max_lag:
        return 0.0
    return float(max(0.0, r[start : max_lag + 1].max()))


def hand_motion(
    points: np.ndarray, diag: float, fps: float, cfg: MotionCfg, min_amplitude: float = 0.004
) -> HandMotion:
    """Compute :class:`HandMotion` from an (N, 2) trajectory of palm centers."""
    pts = np.asarray(points, dtype=float)
    if len(pts) < 2:
        return HandMotion()
    norm = pts / diag
    v = np.diff(norm, axis=0)
    speed = np.linalg.norm(v, axis=1)
    acc = np.diff(v, axis=0) if len(v) > 1 else np.zeros((1, 2))
    jerk = np.diff(acc, axis=0) if len(acc) > 1 else np.zeros((1, 2))
    net = norm[-1] - norm[0]
    net_len = float(np.linalg.norm(net))
    still = 0
    for s in speed[::-1]:
        if s < cfg.still_speed:
            still += 1
        else:
            break
    amp = norm.std(axis=0)
    period = 0.0
    circ = 0.0
    if amp.max() >= min_amplitude:
        px = periodicity_score(norm[:, 0], cfg.periodicity_min_lag, cfg.periodicity_max_lag)
        py = periodicity_score(norm[:, 1], cfg.periodicity_min_lag, cfg.periodicity_max_lag)
        w = amp / amp.sum()
        period = float(w[0] * px + w[1] * py)
        if period >= cfg.periodicity_threshold:
            circ = float(amp.min() / amp.max())
    return HandMotion(
        speed=float(speed.mean()),
        max_speed=float(speed.max()),
        direction=(float(net[0] / net_len), float(net[1] / net_len)) if net_len > 1e-9 else (0.0, 0.0),
        vertical=float(net[1]),
        acceleration=float(np.linalg.norm(acc, axis=1).mean()),
        energy=float((speed**2).mean()),
        stillness_s=still / fps if fps else 0.0,
        path_length=float(speed.sum()),
        jerk=float(np.linalg.norm(jerk, axis=1).mean()),
        periodicity=period,
        circularity=circ,
    )


class MotionAnalyzer:
    """Keeps per-hand trajectories and produces a :class:`MotionSummary` each frame."""

    def __init__(self, cfg: MotionCfg, fps: float) -> None:
        self.cfg = cfg
        self.fps = fps
        self._hands: dict[str, deque] = {}
        self._persons: dict[int, deque] = {}
        self._last_seen: dict[str, int] = {}

    def reset(self) -> None:
        self._hands.clear()
        self._persons.clear()
        self._last_seen.clear()

    def update(self, ctx: FrameContext) -> MotionSummary:
        diag = ctx.diag
        summary = MotionSummary()
        for h in ctx.hands:
            dq = self._hands.setdefault(h.key, deque(maxlen=self.cfg.window))
            dq.append(h.palm_center)
            self._last_seen[h.key] = ctx.frame_idx
            summary.hands[h.key] = hand_motion(np.array(dq), diag, self.fps, self.cfg)
        for key in [k for k, f in self._last_seen.items() if ctx.frame_idx - f > self.cfg.window]:
            self._hands.pop(key, None)
            self._last_seen.pop(key, None)
        for o in ctx.objects:
            summary.objects[o.track_id] = o.speed
        for p in ctx.persons:
            dq = self._persons.setdefault(p.track_id, deque(maxlen=self.cfg.window))
            dq.append(p.bbox.center)
            if len(dq) >= 2:
                pts = np.asarray(dq) / diag
                summary.persons[p.track_id] = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).mean())
            else:
                summary.persons[p.track_id] = 0.0
        return summary


def speed_per_second(speed_per_frame: float, fps: float) -> float:
    return speed_per_frame * fps

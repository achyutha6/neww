"""Keyframe selection and VLM trigger policy.

The VLM is never run on every frame. It is triggered when an interaction
starts/ends/changes, when the recognised activity changes, when confidence is
low, or when a refresh interval elapses, and never more often than the
cooldown. Each trigger sends 1-3 sharp, mutually different recent frames.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from hbu.config import TriggerCfg
from hbu.schemas import FrameContext


def sharpness(frame: np.ndarray) -> float:
    """Variance of the Laplacian (higher = sharper)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


@dataclass
class _Buffered:
    frame_idx: int
    image: np.ndarray
    sharpness: float
    thumb: np.ndarray


class KeyframeBuffer:
    def __init__(self, maxlen: int = 30, max_side: int = 768) -> None:
        self.items: deque[_Buffered] = deque(maxlen=maxlen)
        self.max_side = max_side

    def clear(self) -> None:
        self.items.clear()

    def add(self, frame_idx: int, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        s = min(1.0, self.max_side / max(h, w))
        img = cv2.resize(frame, (int(w * s), int(h * s))) if s < 1 else frame.copy()
        thumb = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (32, 24)).astype(np.float32)
        self.items.append(_Buffered(frame_idx, img, sharpness(img), thumb))

    def select(self, k: int, min_change: float = 4.0) -> list[tuple[int, np.ndarray]]:
        """Pick up to ``k`` frames: the sharpest frame of each of ``k`` equal time slices,
        skipping slices whose pick is nearly identical to an earlier pick."""
        items = list(self.items)
        if not items or k <= 0:
            return []
        k = min(k, len(items))
        bounds = np.linspace(0, len(items), k + 1).astype(int)
        picks: list[_Buffered] = []
        for a, b in zip(bounds[:-1], bounds[1:], strict=False):
            chunk = items[a:b] or items[-1:]
            best = max(chunk, key=lambda it: it.sharpness)
            if all(float(np.abs(best.thumb - p.thumb).mean()) >= min_change for p in picks):
                picks.append(best)
        if items[-1] not in picks and len(picks) < k:
            picks.append(items[-1])
        picks.sort(key=lambda it: it.frame_idx)
        return [(p.frame_idx, p.image) for p in picks]


class TriggerPolicy:
    def __init__(self, cfg: TriggerCfg, every_n_frames: int = 0) -> None:
        self.cfg = cfg
        self.every_n_frames = every_n_frames
        self.reset()

    def reset(self) -> None:
        self.last_trigger_t = -1e9
        self.last_label: str | None = None
        self.count = 0

    def check(self, ctx: FrameContext) -> str | None:
        """Return the trigger reason for this frame, or None."""
        label = ctx.activity.activity_label if ctx.activity else None
        reason: str | None = None
        if self.every_n_frames > 0:
            reason = "every_n_frames" if ctx.frame_idx % self.every_n_frames == 0 else None
        else:
            since = ctx.timestamp - self.last_trigger_t
            if since < self.cfg.cooldown_s:
                return None  # a pending activity change is reported once the cooldown is over
            if self.cfg.on_interaction_change and ctx.interaction_events:
                reason = "interaction_" + ctx.interaction_events[0].kind
            elif self.cfg.on_activity_change and label is not None and label != self.last_label:
                reason = "activity_change"
            elif ctx.activity is not None and ctx.activity.confidence < self.cfg.low_confidence and ctx.interactions:
                reason = "low_confidence"
            elif since >= self.cfg.refresh_interval_s and (ctx.interactions or ctx.activity is not None):
                reason = "refresh"
        if reason:
            self.last_trigger_t = ctx.timestamp
            self.last_label = label
            self.count += 1
        return reason

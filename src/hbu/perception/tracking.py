"""Track bookkeeping: history, velocity, ghost persistence and a fallback IoU tracker."""

from __future__ import annotations

import math
from collections import deque

from hbu.config import TrackerCfg
from hbu.schemas import Detection, Track


class TrackManager:
    """Maintains per-track state across frames.

    Detections that already carry a ``track_id`` (ByteTrack, synthetic ground
    truth) are used as-is. Detections without one are greedily matched by IoU
    to existing tracks of the same label, or start a new track. Tracks that
    disappear stay alive as "ghosts" for ``ghost_frames`` so a brief occlusion
    by a hand does not delete the object.
    """

    def __init__(self, cfg: TrackerCfg) -> None:
        self.cfg = cfg
        self.tracks: dict[int, Track] = {}
        self._next_id = 10_000  # fallback ids never collide with detector ids
        self._diag = 1.0

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 10_000

    def _assign_ids(self, detections: list[Detection]) -> None:
        free = [d for d in detections if d.track_id is None]
        if not free:
            return
        taken = {d.track_id for d in detections if d.track_id is not None}
        candidates = [t for t in self.tracks.values() if t.track_id not in taken]
        pairs = sorted(
            ((d.bbox.iou(t.bbox), i, t.track_id) for i, d in enumerate(free) for t in candidates if t.label == d.label),
            reverse=True,
        )
        used_det: set[int] = set()
        used_trk: set[int] = set()
        for iou, i, tid in pairs:
            if iou < self.cfg.match_iou or i in used_det or tid in used_trk:
                continue
            free[i].track_id = tid
            used_det.add(i)
            used_trk.add(tid)
        for d in free:
            if d.track_id is None:
                d.track_id = self._next_id
                self._next_id += 1

    def _update_motion(self, track: Track) -> None:
        h = track.history
        k = min(self.cfg.velocity_frames, len(h) - 1)
        if k <= 0:
            track.velocity, track.speed = (0.0, 0.0), 0.0
            return
        (f0, b0), (f1, b1) = h[-1 - k], h[-1]
        frames = max(1, f1 - f0)
        (x0, y0), (x1, y1) = b0.center, b1.center
        vx, vy = (x1 - x0) / frames, (y1 - y0) / frames
        track.velocity = (vx, vy)
        track.speed = math.hypot(vx, vy) / self._diag

    def update(self, detections: list[Detection], frame_idx: int, frame_size: tuple[int, int]) -> list[Track]:
        self._diag = math.hypot(*frame_size) or 1.0
        self._assign_ids(detections)
        seen: set[int] = set()
        for d in detections:
            tid = int(d.track_id)  # assigned above
            seen.add(tid)
            t = self.tracks.get(tid)
            if t is None:
                t = Track(
                    track_id=tid,
                    label=d.label,
                    bbox=d.bbox,
                    raw_label=d.raw_label,
                    conf=d.conf,
                    history=deque(maxlen=self.cfg.history_len),
                    first_seen=frame_idx,
                )
                self.tracks[tid] = t
            t.bbox, t.conf, t.ghost, t.last_seen = d.bbox, d.conf, False, frame_idx
            t.raw_label = d.raw_label or t.raw_label
            t.history.append((frame_idx, d.bbox))
            self._update_motion(t)
        for tid in list(self.tracks):
            if tid in seen:
                continue
            t = self.tracks[tid]
            if frame_idx - t.last_seen > self.cfg.ghost_frames:
                del self.tracks[tid]
            else:
                t.ghost = True
        return self.active()

    def predict(self, frame_idx: int) -> list[Track]:
        """Extrapolate tracks by their velocity on frames where the detector is skipped."""
        for t in self.tracks.values():
            last_f = t.history[-1][0] if t.history else frame_idx
            dt = frame_idx - last_f
            if dt > 0 and not t.ghost:
                vx, vy = t.velocity
                t.bbox = t.history[-1][1].shifted(vx * dt, vy * dt)
        return self.active()

    def active(self) -> list[Track]:
        return sorted(self.tracks.values(), key=lambda t: t.track_id)

    def get(self, track_id: int) -> Track | None:
        return self.tracks.get(track_id)

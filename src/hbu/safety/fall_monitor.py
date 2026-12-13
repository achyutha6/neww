"""Per-person fall state machine: a person falls and does not get up -> alarm.

States::

    MONITORING -> POSSIBLE_FALL -> CONFIRMED_DOWN -> CHECK_IN -> PRE_ALARM -> ALARM
    RECOVERED          stable upright for ``recover_s`` (resets the timer)
    CANCELLED_BY_USER  the person (or a helper) said they are OK (resets the timer)
    PERSON_LOST        not visible after a fall; the timer keeps running

The countdown runs from the moment of the fall and resets **only** on a stable recovery or a
cancel; a brief attempt to get up does not reset it. Possible injury indicators (observations,
never a diagnosis) shorten the countdown by ``urgent_factor``. All times are timestamps in
seconds (real time), so the behaviour is the same at 3 fps and at 30 fps.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from hbu.pose.features import FeatureSettings, PoseFeatures, PoseFeatureTracker
from hbu.safety.config import FallCfg
from hbu.schemas import PersonState


class FallState(str, Enum):
    MONITORING = "MONITORING"
    POSSIBLE_FALL = "POSSIBLE_FALL"
    CONFIRMED_DOWN = "CONFIRMED_DOWN"
    CHECK_IN = "CHECK_IN"
    PRE_ALARM = "PRE_ALARM"
    ALARM = "ALARM"
    RECOVERED = "RECOVERED"
    CANCELLED_BY_USER = "CANCELLED_BY_USER"
    PERSON_LOST = "PERSON_LOST"


LEVEL_STATES = {1: FallState.CHECK_IN, 2: FallState.PRE_ALARM, 3: FallState.ALARM}
WATCHING = (FallState.MONITORING, FallState.RECOVERED)

# Possible injury indicators: what was *observed*. The wording never claims an injury.
NO_MOVEMENT = "no movement after the fall"
FAILED_RISES = "repeated attempts to get up"
CLUTCH = "hand held to the {part}"
CRAWLING = "crawling along the floor"
NO_RESPONSE = "no response to the check-in"


@dataclass
class FallEvent:
    t: float
    person_id: int
    state: FallState
    reason: str
    seconds_since_fall: float | None = None
    indicators: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "t": round(self.t, 2),
            "person_id": self.person_id,
            "state": self.state.value,
            "reason": self.reason,
            "seconds_since_fall": None if self.seconds_since_fall is None else round(self.seconds_since_fall, 1),
            "indicators": list(self.indicators),
        }


@dataclass
class PersonFallTracker:
    person_id: int
    cfg: FallCfg
    features: PoseFeatureTracker
    state: FallState = FallState.MONITORING
    last_seen: float = 0.0
    lost: bool = False
    fall_t: float | None = None
    level: int = 0  # 0 none, 1 check-in, 2 pre-alarm, 3 alarm
    check_in_t: float | None = None
    cancelled_t: float | None = None
    indicators: dict[str, float] = field(default_factory=dict)  # indicator -> first seen
    failed_rises: int = 0
    rising: bool = False
    responded: bool = False  # moved visibly after the check-in (no 'no response' indicator)
    upright_since: float | None = None
    still_since: float | None = None
    clutch_since: dict[str, float] = field(default_factory=dict)
    crawl_since: float | None = None
    last_features: PoseFeatures | None = None

    # ------------------------------------------------------------------ helpers
    @property
    def in_episode(self) -> bool:
        return self.fall_t is not None

    def _event(self, now: float, reason: str) -> FallEvent:
        since = None if self.fall_t is None else now - self.fall_t
        return FallEvent(now, self.person_id, self.state, reason, since, tuple(self.indicators))

    def _set(self, state: FallState, now: float, reason: str) -> FallEvent:
        self.state = state
        return self._event(now, reason)

    def _upright(self, f: PoseFeatures) -> bool:
        p = self.cfg.posture
        return f.torso_deg <= p.upright_max_torso_deg and f.centre_drop <= p.upright_max_drop

    def _down(self, f: PoseFeatures) -> bool:
        p = self.cfg.posture
        return f.torso_deg >= p.down_min_torso_deg and f.centre_drop >= p.down_min_drop

    def _start_episode(self, now: float) -> None:
        self.fall_t = now
        self.level = 0
        self.check_in_t = self.cancelled_t = None
        self.indicators, self.clutch_since = {}, {}
        self.failed_rises, self.rising, self.responded = 0, False, False
        self.upright_since = self.still_since = self.crawl_since = None

    def _end_episode(self) -> None:
        self._start_episode(0.0)
        self.fall_t = None

    def _indicate(self, name: str, now: float) -> list[FallEvent]:
        if name in self.indicators:
            return []
        self.indicators[name] = now
        return [self._event(now, f"possible injury indicator: {name}")]

    def thresholds(self) -> list[float]:
        tl = self.cfg.timeline
        factor = self.cfg.urgent_factor if self.indicators else 1.0
        return [tl.check_in_s * factor, tl.pre_alarm_s * factor, tl.alarm_s * factor]

    # ------------------------------------------------------------------ time-only progress
    def tick(self, now: float) -> list[FallEvent]:
        """Advance the countdown (also while the person is not visible)."""
        events: list[FallEvent] = []
        if not self.in_episode or self.state in (FallState.POSSIBLE_FALL, FallState.CANCELLED_BY_USER):
            return events
        ind = self.cfg.indicators
        if self.check_in_t is not None and not self.responded and now - self.check_in_t >= ind.response_s:
            events += self._indicate(NO_RESPONSE, now)
        thr = self.thresholds()
        while self.level < 3 and now - self.fall_t >= thr[self.level]:  # type: ignore[operator]
            self.level += 1
            if self.level == 1:
                self.check_in_t = now
            reason = {1: "still down: check in", 2: "no recovery: alarm soon unless cancelled", 3: "alarm"}[self.level]
            if self.lost:
                reason += " (person not visible)"
            if self.indicators:
                reason += "; countdown shortened by possible injury indicators"
            events.append(self._set(LEVEL_STATES[self.level], now, reason))
        return events

    # ------------------------------------------------------------------ per observation
    def observe(self, person: PersonState, now: float) -> list[FallEvent]:
        events: list[FallEvent] = []
        self.last_seen = now
        f = self.features.update(now, person.pose, person.bbox)
        self.last_features = f
        if self.lost:
            self.lost = False
            if self.in_episode:
                state = LEVEL_STATES.get(self.level, FallState.CONFIRMED_DOWN)
                events.append(self._set(state, now, "person visible again"))
        if not f.valid:
            return events + self.tick(now)
        up, down = self._upright(f), self._down(f)
        if self.check_in_t is not None and f.motion >= self.cfg.indicators.respond_speed:
            self.responded = True

        if self.state in WATCHING:
            d = self.cfg.detect
            if f.has_reference and down and f.window_drop >= d.min_drop and f.drop_speed >= d.min_speed:
                self._start_episode(now)
                reason = f"fast drop of {f.window_drop:.2f} body heights at {f.drop_speed:.1f}/s to the floor"
                events.append(self._set(FallState.POSSIBLE_FALL, now, reason))
            return events

        if self.state == FallState.CANCELLED_BY_USER:
            return events + self._after_cancel(f, up, now)

        if self.state == FallState.POSSIBLE_FALL:
            if up:
                self._end_episode()
                return events + [self._set(FallState.MONITORING, now, "upright again: stumble, not a fall")]
            if now - self.fall_t >= self.cfg.confirm_s:  # type: ignore[operator]
                events.append(self._set(FallState.CONFIRMED_DOWN, now, "still on the floor"))

        # recovery: only a *stable* upright posture resets the countdown
        if up:
            self.upright_since = self.upright_since if self.upright_since is not None else now
            if now - self.upright_since >= self.cfg.recover_s:
                after = " after the alarm" if self.level == 3 else ""
                self._end_episode()
                return events + [self._set(FallState.RECOVERED, now, f"stable upright again{after}")]
        else:
            self.upright_since = None

        if self.state != FallState.POSSIBLE_FALL:
            events += self._indicators(f, up, down, now)
        return events + self.tick(now)

    def _indicators(self, f: PoseFeatures, up: bool, down: bool, now: float) -> list[FallEvent]:
        ind = self.cfg.indicators
        events: list[FallEvent] = []
        if down:
            if self.rising:
                self.rising = False
                self.failed_rises += 1
                if self.failed_rises >= ind.failed_rises:
                    events += self._indicate(FAILED_RISES, now)
        else:
            self.rising = True
        if not down:
            self.still_since = self.crawl_since = None
            self.clutch_since = {}
            return events
        # no movement
        if f.motion < ind.still_speed:
            self.still_since = self.still_since if self.still_since is not None else now
            if now - self.still_since >= ind.no_movement_s:
                events += self._indicate(NO_MOVEMENT, now)
        else:
            self.still_since = None
        # a hand held to the head, chest or hip
        g, radius = f.geometry, ind.clutch_radius * f.ref_height
        parts = {"head": [g.head] if g.head else [], "chest": [g.chest] if g.chest else [], "hip": g.hips}
        for part, points in parts.items():
            near = any(((w[0] - p[0]) ** 2 + (w[1] - p[1]) ** 2) ** 0.5 <= radius for w in g.wrists for p in points)
            if near:
                since = self.clutch_since.setdefault(part, now)
                if now - since >= ind.clutch_s:
                    events += self._indicate(CLUTCH.format(part=part), now)
            else:
                self.clutch_since.pop(part, None)
        # crawling
        if f.horizontal_speed >= ind.crawl_speed:
            self.crawl_since = self.crawl_since if self.crawl_since is not None else now
            if now - self.crawl_since >= ind.crawl_s:
                events += self._indicate(CRAWLING, now)
        else:
            self.crawl_since = None
        return events

    def _after_cancel(self, f: PoseFeatures, up: bool, now: float) -> list[FallEvent]:
        if up:
            self.upright_since = self.upright_since if self.upright_since is not None else now
            if now - self.upright_since >= self.cfg.recover_s:
                self.cancelled_t = None
                return [self._set(FallState.MONITORING, now, "upright again after the cancel")]
            return []
        self.upright_since = None
        if self.cancelled_t is not None and now - self.cancelled_t >= self.cfg.rearm_after_cancel_s:
            self._start_episode(now)
            return [self._set(FallState.CONFIRMED_DOWN, now, "still on the floor long after the cancel")]
        return []

    def cancel(self, now: float) -> list[FallEvent]:
        if not self.in_episode:
            return []
        self._end_episode()
        self.cancelled_t = now
        return [self._set(FallState.CANCELLED_BY_USER, now, "cancelled: the person said they are OK")]

    def mark_lost(self, now: float) -> list[FallEvent]:
        self.lost = True
        return [self._set(FallState.PERSON_LOST, now, "not visible after a fall; the countdown continues")]

    def status(self, now: float) -> dict[str, Any]:
        thr = self.thresholds()
        nxt = None
        if self.in_episode and self.level < 3 and self.state != FallState.POSSIBLE_FALL:
            nxt = round(max(0.0, self.fall_t + thr[self.level] - now), 1)  # type: ignore[operator]
        return {
            "person_id": self.person_id,
            "state": self.state.value,
            "seconds_since_fall": None if self.fall_t is None else round(now - self.fall_t, 1),
            "next_step_in_s": nxt,
            "indicators": list(self.indicators),
            "failed_rises": self.failed_rises,
            "visible": not self.lost,
        }


class FallMonitor:
    """Tracks every person; ``update`` takes the people of one frame and a timestamp."""

    def __init__(self, cfg: FallCfg, clock: Callable[[], float] = time.monotonic) -> None:
        self.cfg = cfg
        self.clock = clock
        self.trackers: dict[int, PersonFallTracker] = {}
        self.events: list[FallEvent] = []
        p = cfg.posture
        self._feature_settings = FeatureSettings(
            window_s=cfg.detect.window_s, upright_max_torso_deg=p.upright_max_torso_deg, min_conf=cfg.min_keypoint_conf
        )

    def reset(self) -> None:
        self.trackers.clear()
        self.events.clear()

    def _tracker(self, pid: int) -> PersonFallTracker:
        if pid not in self.trackers:
            lost = [t for t in self.trackers.values() if t.lost]
            if len(lost) == 1:  # one person left the view after a fall and someone reappears: same person
                tr = self.trackers.pop(lost[0].person_id)
                tr.person_id = pid
                self.trackers[pid] = tr
            else:
                self.trackers[pid] = PersonFallTracker(pid, self.cfg, PoseFeatureTracker(self._feature_settings))
        return self.trackers[pid]

    def update(self, persons: list[PersonState], now: float | None = None) -> list[FallEvent]:
        now = self.clock() if now is None else now
        events: list[FallEvent] = []
        seen = set()
        for p in persons:
            seen.add(p.track_id)
            events += self._tracker(p.track_id).observe(p, now)
        for pid, tr in list(self.trackers.items()):
            if pid in seen:
                continue
            if now - tr.last_seen < self.cfg.lost_s:
                events += tr.tick(now)
            elif tr.in_episode:
                if not tr.lost:
                    events += tr.mark_lost(now)
                events += tr.tick(now)
            else:
                del self.trackers[pid]  # left while upright (or after a cancel): nothing to do
        self.events += events
        return events

    def cancel(self, person_id: int | None = None, now: float | None = None) -> list[FallEvent]:
        """The user (or a helper) says they are OK: stops the countdown for one or all people."""
        now = self.clock() if now is None else now
        events: list[FallEvent] = []
        for pid, tr in self.trackers.items():
            if person_id is None or pid == person_id:
                events += tr.cancel(now)
        self.events += events
        return events

    def status(self, now: float | None = None) -> list[dict[str, Any]]:
        now = self.clock() if now is None else now
        return [tr.status(now) for tr in self.trackers.values()]

    @property
    def alarm(self) -> bool:
        return any(tr.state == FallState.ALARM for tr in self.trackers.values())

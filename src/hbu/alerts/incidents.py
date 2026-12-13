"""Turns fall events into alarm alerts for the alert log: one incident = one escalation.

An incident starts with a possible fall. At ALARM it is escalated once (later ALARM
events of the same incident, e.g. after the person reappears with a new track id, are
de-duplicated). While the alarm lasts a "still down" reminder goes out every
``reminder_min`` minutes; recovery or a cancel after an escalation sends "resolved".
Times are the monitor's clock (real seconds; a test run may accelerate it).
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass

from hbu.alerts.base import ALARM, RESOLVED, STILL_DOWN, Alert, AlertSink
from hbu.safety.config import AlertsCfg
from hbu.safety.fall_monitor import FallEvent, FallState

log = logging.getLogger(__name__)

ENDS = (FallState.RECOVERED, FallState.CANCELLED_BY_USER, FallState.MONITORING)
SAME_FALL_S = 1.0  # two events whose fall times differ less than this belong to one incident


@dataclass
class Incident:
    id: str
    person_id: int
    fall_t: float
    indicators: tuple[str, ...] = ()
    reason: str = ""
    escalated_t: float | None = None
    last_reminder_t: float | None = None
    reminders: int = 0


class AlertManager:
    def __init__(
        self,
        cfg: AlertsCfg,
        sinks: list[AlertSink],
        time_scale: float = 1.0,
        wall: Callable[[], float] = time.time,
    ) -> None:
        self.cfg = cfg
        self.sinks = sinks
        self.time_scale = time_scale
        self.wall = wall
        self.incidents: dict[int, Incident] = {}
        self.sent: list[Alert] = []

    # ------------------------------------------------------------------ dispatch
    def _dispatch(self, alert: Alert) -> None:
        self.sent.append(alert)
        for s in self.sinks:
            try:
                s.send(alert)
            except Exception as exc:  # one broken sink must not stop the others (or the alarm)
                log.error("Alert sink %s failed: %s", s.name, type(exc).__name__)

    def _alert(self, kind: str, inc: Incident, now: float, snapshot: str | None = None, reason: str = "") -> Alert:
        return Alert(
            kind=kind,
            incident_id=inc.id,
            person_name=self.cfg.person_name,
            camera_name=self.cfg.camera_name,
            wall_time=self.wall(),
            seconds_down=round(now - inc.fall_t, 1),
            indicators=inc.indicators,
            reason=reason or inc.reason,
            snapshot=snapshot,
            time_scale=self.time_scale,
        )

    # ------------------------------------------------------------------ incidents
    def _find(self, e: FallEvent) -> Incident | None:
        inc = self.incidents.get(e.person_id)
        if inc is not None or e.seconds_since_fall is None:
            return inc
        fall_t = e.t - e.seconds_since_fall
        for pid, other in list(self.incidents.items()):  # same fall seen under a new track id
            if abs(other.fall_t - fall_t) < SAME_FALL_S:
                del self.incidents[pid]
                other.person_id = e.person_id
                self.incidents[e.person_id] = other
                return other
        return None

    def handle(
        self, events: list[FallEvent], now: float, snapshot: Callable[[], str | None] | None = None
    ) -> list[Alert]:
        out: list[Alert] = []
        for e in events:
            inc = self._find(e)
            if e.state in ENDS:
                inc = self.incidents.pop(e.person_id, None) if inc is not None else None
                if inc is not None and inc.escalated_t is not None:
                    why = "recovered: stable upright again" if e.state == FallState.RECOVERED else e.reason
                    out.append(self._alert(RESOLVED, inc, now, reason=why))
                continue
            if inc is None:
                if e.seconds_since_fall is None:
                    continue
                inc = Incident(uuid.uuid4().hex[:10], e.person_id, e.t - e.seconds_since_fall)
                self.incidents[e.person_id] = inc
            inc.indicators = e.indicators or inc.indicators
            inc.reason = e.reason
            if e.state == FallState.ALARM and inc.escalated_t is None:
                inc.escalated_t = inc.last_reminder_t = now
                out.append(self._alert(ALARM, inc, now, snapshot() if snapshot else None))
        out += self.tick(now)
        for a in out:
            self._dispatch(a)
        return out

    def tick(self, now: float) -> list[Alert]:
        """'Still down' reminders (called from :meth:`handle`)."""
        out = []
        every = self.cfg.reminder_min * 60.0
        for inc in self.incidents.values():
            if inc.escalated_t is not None and now - inc.last_reminder_t >= every:  # type: ignore[operator]
                inc.last_reminder_t = now
                inc.reminders += 1
                out.append(self._alert(STILL_DOWN, inc, now))
        return out

    @property
    def escalated(self) -> bool:
        return any(i.escalated_t is not None for i in self.incidents.values())

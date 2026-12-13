"""Alarm alerts: one record type and the sinks that record it.

Every sink gets the same :class:`Alert`. The JSONL log sink is always on; :class:`MockSink`
collects alerts in tests. (HBU sends no email: the alarm is the siren, the voice and the screen.)
Records never contain addresses, passwords or images (only the snapshot's file path).
"""

from __future__ import annotations

import json
import threading
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

ALARM = "alarm"  # the escalation: once per incident
STILL_DOWN = "still_down"  # reminder every N minutes while the alarm lasts
RESOLVED = "resolved"  # recovered or cancelled after an alarm
TEST = "test"  # kept so old alert logs still read
KINDS = (ALARM, STILL_DOWN, RESOLVED, TEST)


@dataclass
class Alert:
    kind: str
    incident_id: str
    person_name: str
    camera_name: str
    wall_time: float  # time.time() when the alert was raised
    seconds_down: float | None = None
    indicators: tuple[str, ...] = ()
    reason: str = ""
    snapshot: str | None = None  # path of the alarm snapshot (JPEG)
    time_scale: float = 1.0  # > 1: test run with an accelerated clock (never a real event)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def when(self) -> str:
        return datetime.fromtimestamp(self.wall_time).strftime("%Y-%m-%d %H:%M:%S")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["indicators"] = list(self.indicators)
        d["time"] = self.when
        return d


class AlertSink(ABC):
    name = "sink"

    @abstractmethod
    def send(self, alert: Alert) -> None:
        """Deliver (or queue) the alert. Must return quickly: never blocks the alarm."""

    def status(self) -> dict[str, Any]:
        return {"name": self.name}

    def close(self) -> None:
        """Stop background work."""


class JsonlSink(AlertSink):
    """Always on: one JSON line per alert in ``<dir>/alerts.jsonl``."""

    name = "log"

    def __init__(self, directory: str | Path) -> None:
        self.path = Path(directory) / "alerts.jsonl"
        self._lock = threading.Lock()

    def send(self, alert: Alert) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(alert.to_dict()) + "\n")

    def status(self) -> dict[str, Any]:
        return {"name": self.name, "path": str(self.path)}


class MockSink(AlertSink):
    name = "mock"

    def __init__(self) -> None:
        self.alerts: list[Alert] = []

    def send(self, alert: Alert) -> None:
        self.alerts.append(alert)

    def kinds(self) -> list[str]:
        return [a.kind for a in self.alerts]

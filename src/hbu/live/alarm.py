"""What the person hears and sees: spoken check-ins, a banner, and the siren.

The siren starts at ALARM and repeats until the person recovers or cancels, or until
``siren_max_s`` (real seconds) has passed; the alarm itself (screen and alert log)
stay active after the siren stops. All sound is non-blocking.
"""

from __future__ import annotations

import itertools
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

from hbu.alerts.siren import SoundPlayer
from hbu.safety.config import AlarmCfg
from hbu.safety.fall_monitor import FallEvent, FallState

S = FallState
LEVELS = {"none": 0, "info": 1, "warn": 2, "alarm": 3}


class AlarmController:
    def __init__(
        self,
        cfg: AlarmCfg,
        player: SoundPlayer,
        siren_path: Path,
        speak: Callable[[str], None] | None = None,
    ) -> None:
        self.cfg = cfg
        self.player = player
        self.siren_path = siren_path
        self._speak = speak
        self.banner: dict[str, str] = {"text": "", "level": "none"}
        self.siren_on = False
        self.siren_started: float | None = None
        self.siren_timed_out = False
        self.test_until: float | None = None
        self.messages: deque[dict[str, Any]] = deque(maxlen=20)
        self._ids = itertools.count(1)

    # ------------------------------------------------------------------ outputs
    def say(self, text: str, now: float) -> None:
        """Show the message (the browser page may speak it) and speak it on this computer."""
        self.messages.append({"id": next(self._ids), "t": round(now, 2), "text": text})
        if self.cfg.speak and self._speak is not None and not self.siren_on:
            self._speak(text)

    def start_siren(self, now: float) -> None:
        if not self.siren_on:
            self.siren_on, self.siren_started, self.siren_timed_out = True, now, False
            self.player.play(self.siren_path, loop=True)

    def stop_siren(self) -> None:
        if self.siren_on:
            self.player.stop()
        self.siren_on, self.siren_started = False, None

    # ------------------------------------------------------------------ events
    def on_events(self, events: list[FallEvent], now: float, seconds_to_alarm: Callable[[int], float | None]) -> None:
        m = self.cfg.messages
        for e in events:
            if e.state == S.CHECK_IN and "visible again" not in e.reason:
                self.banner = {"text": "Are you OK? Raise both arms or press I am OK.", "level": "warn"}
                self.say(m.check_in, now)
            elif e.state == S.PRE_ALARM and "visible again" not in e.reason:
                left = seconds_to_alarm(e.person_id)
                secs = max(1, int(round(left))) if left is not None else 30
                self.banner = {"text": f"Alarm in {secs} s unless you cancel.", "level": "warn"}
                self.say(m.pre_alarm.format(seconds=secs), now)
            elif e.state == S.ALARM and "visible again" not in e.reason:
                self.banner = {"text": "ALARM: possible fall - someone needs to help now", "level": "alarm"}
                self.start_siren(now)
                self.say(m.alarm, now)  # shown and spoken by the browser page; this computer sounds the siren
            elif e.state in (S.RECOVERED, S.CANCELLED_BY_USER):
                self.stop_siren()
                self.test_until = None
                self.banner = {"text": "", "level": "none"}
                self.say(m.recovered if e.state == S.RECOVERED else m.cancelled, now)

    def test_alarm(self, now: float) -> None:
        self.test_until = now + self.cfg.test_alarm_s
        self.banner = {"text": "TEST ALARM (no one has fallen)", "level": "alarm"}
        self.messages.append({"id": next(self._ids), "t": round(now, 2), "text": "This is a test of the alarm."})
        self.start_siren(now)

    def cancel_test(self) -> bool:
        if self.test_until is None:
            return False
        self.test_until = None
        self.stop_siren()
        self.banner = {"text": "", "level": "none"}
        return True

    def tick(self, now: float, alarm_active: bool) -> None:
        if self.test_until is not None and now >= self.test_until:
            self.cancel_test()
        if self.siren_on and self.siren_started is not None and now - self.siren_started >= self.cfg.siren_max_s:
            self.stop_siren()
            self.siren_timed_out = True
            self.banner = {
                "text": "ALARM: siren stopped after the maximum time - someone needs to help now",
                "level": "alarm",
            }
        if self.siren_on and not alarm_active and self.test_until is None:
            self.stop_siren()  # e.g. the alarm ended without a recovery event (monitor reset)
            self.banner = {"text": "", "level": "none"}

    def status(self) -> dict[str, Any]:
        return {
            "banner": self.banner,
            "siren": self.siren_on,
            "siren_timed_out": self.siren_timed_out,
            "test": self.test_until is not None,
            "messages": list(self.messages)[-5:],
        }

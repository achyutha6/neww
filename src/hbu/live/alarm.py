"""What the person hears and sees: spoken check-ins, a banner, and the buzzer (siren).

The buzzer (C2, Q2) starts at the first fall detection (POSSIBLE_FALL; ``alarm.buzzer_from:
alarm`` = only at ALARM) and stays on until dismissed. Stopping (N2):

* before the check-in, the buzzer stops by itself when the fall monitor ends the episode
  because the person got up (a stumble, or a stable recovery);
* once the check-in, warning or alarm stage was reached the buzzer is *latched*: only
  "I AM OK" (button, Space, both arms raised) stops it, even if the person gets up.

``siren_max_s`` > 0 limits the buzzer in real seconds (0 = no limit); the alarm itself
(screen and alert log) is not affected. Spoken check-ins and warnings are still heard:
the monitor pauses the buzzer while a message plays. All sound is non-blocking.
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
EPISODE = (S.POSSIBLE_FALL, S.CONFIRMED_DOWN, S.CHECK_IN, S.PRE_ALARM, S.ALARM)  # a fall episode is under way
LATCHING = (S.CHECK_IN, S.PRE_ALARM, S.ALARM)  # from here on only "I AM OK" stops the buzzer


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
        self.latched = False  # check-in (or later) reached: only "I AM OK" stops the buzzer
        self.test_until: float | None = None
        self.messages: deque[dict[str, Any]] = deque(maxlen=20)
        self._ids = itertools.count(1)

    # ------------------------------------------------------------------ outputs
    def say(self, text: str, now: float) -> None:
        """Show the message (the browser page may speak it) and speak it on this computer."""
        self.messages.append({"id": next(self._ids), "t": round(now, 2), "text": text})
        if self.cfg.speak and self._speak is not None:
            self._speak(text)  # the monitor pauses the buzzer while the message plays

    def start_siren(self, now: float) -> None:
        if not self.siren_on:
            self.siren_on, self.siren_started, self.siren_timed_out = True, now, False
            self.player.play(self.siren_path, loop=True)

    def stop_siren(self) -> None:
        if self.siren_on:
            self.player.stop()
        self.siren_on, self.siren_started = False, None

    def dismiss(self) -> None:
        """ "I AM OK" (or monitoring stopped): the buzzer stops, latched or not."""
        self.stop_siren()
        self.latched = False
        self.test_until = None
        self.banner = {"text": "", "level": "none"}

    # ------------------------------------------------------------------ events
    def on_events(self, events: list[FallEvent], now: float, seconds_to_alarm: Callable[[int], float | None]) -> None:
        m = self.cfg.messages
        for e in events:
            if e.state in EPISODE and (self.cfg.buzzer_from == "possible_fall" or e.state == S.ALARM):
                self.start_siren(now)
            if e.state in LATCHING and self.siren_on:
                self.latched = True
            if e.state == S.POSSIBLE_FALL:
                self.banner = {"text": "Possible fall detected. Press I am OK if you are fine.", "level": "warn"}
            elif e.state == S.CHECK_IN and "visible again" not in e.reason:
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
            elif e.state == S.CANCELLED_BY_USER:
                self.dismiss()
                self.say(m.cancelled, now)
            elif e.state == S.RECOVERED or (e.state == S.MONITORING and "stumble" in e.reason):
                if self.latched and self.siren_on:  # N2: after the check-in only "I AM OK" stops it
                    self.banner = {"text": "The buzzer stays on until someone presses I am OK.", "level": "warn"}
                else:
                    self.stop_siren()
                    self.banner = {"text": "", "level": "none"}
                if e.state == S.RECOVERED:
                    self.say(m.recovered, now)

    def test_alarm(self, now: float) -> None:
        # test_alarm_s 0: the test buzzer sounds until "I AM OK", like a real one
        self.test_until = now + self.cfg.test_alarm_s if self.cfg.test_alarm_s > 0 else float("inf")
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

    def tick(self, now: float, episode_active: bool) -> None:
        """``episode_active``: some person is in a fall episode (POSSIBLE_FALL ... ALARM)."""
        if self.test_until is not None and now >= self.test_until:
            self.cancel_test()
        limit = self.cfg.siren_max_s
        if self.siren_on and limit > 0 and self.siren_started is not None and now - self.siren_started >= limit:
            self.stop_siren()
            self.siren_timed_out = True
            self.banner = {
                "text": "ALARM: siren stopped after the maximum time - someone needs to help now",
                "level": "alarm",
            }
        if self.siren_on and not episode_active and not self.latched and self.test_until is None:
            self.stop_siren()  # e.g. the episode ended without a recovery event (monitor reset)
            self.banner = {"text": "", "level": "none"}

    def status(self) -> dict[str, Any]:
        return {
            "banner": self.banner,
            "siren": self.siren_on,
            "buzzer_latched": self.latched,
            "siren_timed_out": self.siren_timed_out,
            "test": self.test_until is not None,
            "messages": list(self.messages)[-5:],
        }

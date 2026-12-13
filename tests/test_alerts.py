"""Alarm alerts: incidents (one alarm per fall, reminders, resolved), the JSONL alert log, a
broken sink never stopping the others, and the generated siren. (HBU sends no email.)"""

from __future__ import annotations

import io
import json
import wave

from hbu.alerts import ALARM, RESOLVED, STILL_DOWN, Alert, AlertManager, JsonlSink, MockSink, siren_wav
from hbu.safety.config import AlertsCfg
from hbu.safety.fall_monitor import FallEvent, FallState


def alarm_alert(tmp_path, kind=ALARM, incident="inc1", snapshot=True, scale=1.0) -> Alert:
    snap = None
    if snapshot:
        snap = tmp_path / "snap.jpg"
        snap.write_bytes(b"\xff\xd8\xff\xe0fakejpeg\xff\xd9")
    return Alert(
        kind, incident, "Grandma Rose", "Kitchen", 1_765_000_000.0, 75.0,
        ("no movement after the fall",), "alarm", str(snap) if snap else None, scale,
    )  # fmt: skip


# ---------------------------------------------------------------------- incidents
def ev(t, state, pid=1, since=None, ind=()):
    return FallEvent(t, pid, state, state.value.lower(), since, ind)


def test_incident_escalates_once_reminds_and_resolves():
    sink = MockSink()
    mgr = AlertManager(AlertsCfg(reminder_min=1), [sink], wall=lambda: 1_765_000_000.0)
    mgr.handle([ev(3, FallState.POSSIBLE_FALL, since=0)], 3)
    mgr.handle([ev(63, FallState.ALARM, since=60, ind=("no movement after the fall",))], 63)
    mgr.handle([ev(70, FallState.ALARM, pid=7, since=67)], 70)  # same fall, new track id: no second email
    mgr.handle([], 122)
    mgr.handle([], 124)
    mgr.handle([], 183)  # 60 s after the first reminder (124) not yet reached
    mgr.handle([], 185)
    mgr.handle([ev(190, FallState.CANCELLED_BY_USER, pid=7)], 190)
    assert sink.kinds() == [ALARM, STILL_DOWN, STILL_DOWN, RESOLVED]
    assert sink.alerts[0].indicators == ("no movement after the fall",) and sink.alerts[0].seconds_down == 60
    assert len({a.incident_id for a in sink.alerts}) == 1 and not mgr.incidents


def test_no_alert_without_escalation_and_new_incident_after_end():
    sink = MockSink()
    mgr = AlertManager(AlertsCfg(), [sink])
    mgr.handle([ev(3, FallState.POSSIBLE_FALL, since=0), ev(5, FallState.CHECK_IN, since=10)], 13)
    mgr.handle([ev(20, FallState.RECOVERED)], 20)
    assert sink.alerts == []
    mgr.handle([ev(30, FallState.ALARM, since=60)], 90)
    mgr.handle([ev(95, FallState.RECOVERED)], 95)
    mgr.handle([ev(200, FallState.ALARM, since=60)], 260)
    assert sink.kinds() == [ALARM, RESOLVED, ALARM] and sink.alerts[0].incident_id != sink.alerts[2].incident_id


def test_broken_sink_does_not_stop_others():
    class Broken(MockSink):
        def send(self, alert):
            raise RuntimeError("boom")

    ok = MockSink()
    AlertManager(AlertsCfg(), [Broken(), ok]).handle([ev(60, FallState.ALARM, since=60)], 60)
    assert ok.kinds() == [ALARM]


def test_jsonl_log(tmp_path):
    JsonlSink(tmp_path).send(alarm_alert(tmp_path))
    rec = json.loads((tmp_path / "alerts.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert rec["kind"] == ALARM and rec["person_name"] == "Grandma Rose" and rec["snapshot"].endswith("snap.jpg")


def test_siren_is_a_generated_wav():
    with wave.open(io.BytesIO(siren_wav(seconds=1.0)), "rb") as w:
        assert w.getnchannels() == 1 and w.getframerate() == 22050 and w.getnframes() == 22050

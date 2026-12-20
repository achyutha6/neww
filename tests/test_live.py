"""Live fall monitor with a fake camera and a fake clock (SYNTHETIC skeletons, no waiting):
escalation timing, cancel paths (button, keyboard, both arms raised), recovery reset,
PERSON_LOST, siren limits, test alarm, image warnings, the capture thread, fps
independence at 3, 10 and 30 fps, and the /live API."""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from hbu.alerts import ALARM, RESOLVED, MockPlayer, MockSink
from hbu.app.api import create_app
from hbu.live.camera import CaptureThread, FakeCamera, LatestFrame, VideoFileSource, frame_quality
from hbu.live.monitor import LiveMonitor
from hbu.pose.estimator import MockPoseEstimator
from hbu.safety.config import load_safety_config
from hbu.safety.fall_monitor import FallState
from hbu.safety.gestures import arms_raised
from hbu.schemas import PersonState
from hbu.synthetic.skeleton import FALL_AT, POSES, SkeletonFrame, keypoints, scenario

S = FallState
FPS = (3, 10, 30)


@pytest.fixture
def scfg(cfg, tmp_path):
    return load_safety_config(cfg.path(cfg.safety_file)).updated(
        {"alerts": {"dir": str(tmp_path / "alerts")}, "actions": {"mode": "rules"}}
    )


def make_monitor(cfg, scfg, **over):
    sink, player, spoken = MockSink(), MockPlayer(), []
    s = scfg.updated(over) if over else scfg
    m = LiveMonitor(cfg, s, estimator=MockPoseEstimator([]), player=player, sinks=[sink], speak=spoken.append)
    return m, sink, player, spoken


def people(frame, pid=1):
    return [] if frame.keypoints is None else [PersonState(pid, frame.bbox, pose=frame.keypoints)]


def drive(m, frames, until=None, on_state=None, image=None):
    """Feed frames at their timestamps; ``on_state`` = {state: callback(monitor, t)} (once each)."""
    on_state = dict(on_state or {})
    for f in frames:
        if until is not None and f.t > until:
            break
        for e in m.process(image, f.t, people(f)):
            cb = on_state.pop(e.state, None)
            if cb:
                cb(m, f.t)


def first(m, state):
    return next((e["t"] for e in m.log if e.get("state") == state.value), None)


def raised_arms_frames(t0, seconds, fps, seed=1):
    pose = replace(POSES["lie"], arm=(0, 0), forearm=(0, 0))
    rng = np.random.default_rng(seed)
    n = int(seconds * fps)
    return [SkeletonFrame(t0 + i / fps, keypoints(pose, rng), "arms up") for i in range(n)]


# ---------------------------------------------------------------------- escalation
@pytest.mark.parametrize("fps", FPS)
def test_escalation_timing_fps_independent(cfg, scfg, fps):
    m, sink, player, spoken = make_monitor(cfg, scfg, fall={"indicators": {"response_s": 1000}})
    drive(m, scenario("fall_moving", fps))
    tl = scfg.fall.timeline
    for state, after in ((S.CHECK_IN, tl.check_in_s), (S.PRE_ALARM, tl.pre_alarm_s), (S.ALARM, tl.alarm_s)):
        assert first(m, state) == pytest.approx(FALL_AT + after, abs=1.0 + 1.0 / fps), state
    assert sink.kinds() == [ALARM]  # one escalation, no duplicates
    assert player.calls[0] == ("play", "siren.wav", True) and m.alarm.siren_on
    assert spoken[0].startswith("Are you OK?") and "in 30 seconds" in spoken[1]
    assert m.status()["state"] == "ALARM" and m.status()["banner"]["level"] == "alarm"


def test_same_alarm_time_at_3_10_30_fps(cfg, scfg):
    times = []
    for fps in FPS:
        m, *_ = make_monitor(cfg, scfg)
        drive(m, scenario("fall_still", fps))
        times.append(first(m, S.ALARM))
    assert None not in times and max(times) - min(times) <= 1.0


def test_countdown_in_status(cfg, scfg):
    m, *_ = make_monitor(cfg, scfg, fall={"indicators": {"response_s": 1000}})
    drive(m, scenario("fall_moving", 10), until=FALL_AT + 15)
    s = m.status()
    assert s["state"] == "CHECK_IN" and s["next_step"] == "pre-alarm"
    assert s["countdown_s"] == pytest.approx(first(m, S.POSSIBLE_FALL) + 30 - s["t"], abs=0.2)


# ---------------------------------------------------------------------- cancel paths
@pytest.mark.parametrize("source", ["button", "keyboard"])
def test_cancel_at_check_in(cfg, scfg, source):
    m, sink, player, spoken = make_monitor(cfg, scfg)
    drive(m, scenario("fall_moving", 10), on_state={S.CHECK_IN: lambda mon, t: mon.cancel(source, t)})
    assert first(m, S.CANCELLED_BY_USER) is not None and first(m, S.ALARM) is None
    assert sink.alerts == [] and not m.alarm.siren_on
    assert any(e["kind"] == "cancel" and e.get("source") == source for e in m.log)


def test_cancel_during_alarm_stops_siren_and_resolves(cfg, scfg):
    m, sink, player, _ = make_monitor(cfg, scfg)
    frames = scenario("fall_still", 10)
    drive(m, frames, on_state={S.ALARM: lambda mon, t: None})
    assert m.alarm.siren_on
    m.cancel("button", frames[-1].t)
    assert not m.alarm.siren_on and player.calls[-1][0] == "stop"
    assert sink.kinds() == [ALARM, RESOLVED] and m.status()["banner"]["text"] == ""


def test_both_arms_raised_for_two_seconds_cancels(cfg, scfg):
    m, sink, *_ = make_monitor(cfg, scfg)
    frames = scenario("fall_moving", 10)
    drive(m, frames, until=FALL_AT + 12)
    assert m.status()["state"] == "CHECK_IN"
    drive(m, raised_arms_frames(FALL_AT + 12.1, 2.5, 10))
    assert first(m, S.CANCELLED_BY_USER) is not None
    assert any(e.get("source") == "arms raised" for e in m.log) and sink.alerts == []


def test_arms_raised_briefly_does_not_cancel(cfg, scfg):
    m, *_ = make_monitor(cfg, scfg)
    drive(m, scenario("fall_moving", 10), until=FALL_AT + 12)
    drive(m, raised_arms_frames(FALL_AT + 12.1, 1.0, 10))
    assert first(m, S.CANCELLED_BY_USER) is None


def test_arms_raised_geometry():
    lying = keypoints(POSES["lie"])
    assert not arms_raised(lying) and not arms_raised(keypoints(POSES["stand"]))
    assert arms_raised(keypoints(replace(POSES["lie"], arm=(0, 0), forearm=(0, 0))))


# ---------------------------------------------------------------------- recovery, lost person
def test_recovery_resets_timer_for_next_fall(cfg, scfg):
    m, sink, *_ = make_monitor(cfg, scfg, fall={"indicators": {"response_s": 1000}})
    first_fall = scenario("fall_recover_late", 10)
    drive(m, first_fall)
    assert first(m, S.RECOVERED) is not None and sink.alerts == []
    offset = first_fall[-1].t + 0.1
    second = [replace(f, t=f.t + offset) for f in scenario("fall_moving", 10, seed=3)]
    drive(m, second, until=offset + FALL_AT + 11)
    check_ins = [e["t"] for e in m.log if e.get("state") == "CHECK_IN"]
    assert check_ins[-1] == pytest.approx(offset + FALL_AT + 10, abs=1.2)  # measured from the new fall


def test_person_lost_still_alarms(cfg, scfg):
    m, sink, player, _ = make_monitor(cfg, scfg)
    frames = scenario("fall_leave", 10)
    drive(m, frames)
    assert first(m, S.PERSON_LOST) is not None and first(m, S.ALARM) is not None
    assert sink.kinds() == [ALARM] and m.alarm.siren_on


def test_hard_negative_lie_down_no_alarm(cfg, scfg):
    m, sink, player, spoken = make_monitor(cfg, scfg)
    drive(m, scenario("lie_down", 10))
    assert m.status()["state"] == "MONITORING" and sink.alerts == [] and player.calls == [] and spoken == []


# ---------------------------------------------------------------------- siren, test alarm, snapshot
def test_siren_stops_after_max_duration_alarm_stays(cfg, scfg):
    m, sink, player, _ = make_monitor(cfg, scfg, alarm={"siren_max_s": 5})
    frames = scenario("fall_still", 10)
    drive(m, frames)
    t_alarm = first(m, S.ALARM)
    assert t_alarm is not None and frames[-1].t - t_alarm > 5
    assert not m.alarm.siren_on and m.alarm.siren_timed_out and m.status()["state"] == "ALARM"


def test_test_alarm_sounds_until_i_am_ok_and_sends_nothing(cfg, scfg):
    # C2, Q2: by default the test buzzer sounds until "I AM OK", like a real one
    m, sink, player, _ = make_monitor(cfg, scfg)
    m.test_alarm(t=0.0)
    assert m.alarm.siren_on and m.status()["banner"]["text"].startswith("TEST ALARM")
    m.idle(600.0)
    assert m.alarm.siren_on and sink.alerts == []
    m.cancel("keyboard", t=601.0)
    assert not m.alarm.siren_on and sink.alerts == []
    # test_alarm_s > 0 (a setting): the test ends by itself
    m, sink, *_ = make_monitor(cfg, scfg, alarm={"test_alarm_s": 6})
    m.test_alarm(t=0.0)
    m.idle(3.0)
    assert m.alarm.siren_on
    m.idle(6.1)
    assert not m.alarm.siren_on and sink.alerts == []


# ---------------------------------------------------------------------- buzzer (C2, Q2, N2)
def test_buzzer_starts_at_the_first_fall_detection(cfg, scfg):
    m, sink, player, spoken = make_monitor(cfg, scfg, fall={"indicators": {"response_s": 1000}})
    seen = {}
    drive(m, scenario("fall_moving", 10), until=FALL_AT + 12, on_state={
        S.POSSIBLE_FALL: lambda mon, t: seen.update(possible=(mon.alarm.siren_on, mon.alarm.latched)),
        S.CHECK_IN: lambda mon, t: seen.update(check_in=(mon.alarm.siren_on, mon.alarm.latched)),
    })  # fmt: skip
    assert seen == {"possible": (True, False), "check_in": (True, True)}
    assert player.calls[0] == ("play", "siren.wav", True) and sink.alerts == []  # no alert before ALARM
    assert spoken and spoken[0].startswith("Are you OK?")  # the voice check-in is still given


def test_buzzer_stops_by_itself_when_the_person_gets_up_before_the_check_in(cfg, scfg):
    m, sink, player, _ = make_monitor(cfg, scfg)
    drive(m, scenario("fall_recover", 10))
    assert first(m, S.POSSIBLE_FALL) is not None and first(m, S.RECOVERED) is not None
    assert first(m, S.CHECK_IN) is None
    assert not m.alarm.siren_on and not m.alarm.latched and player.calls[-1][0] == "stop" and sink.alerts == []


def test_a_stumble_does_not_leave_the_buzzer_on(cfg, scfg):
    m, sink, player, _ = make_monitor(cfg, scfg)
    drive(m, scenario("stumble", 10))
    assert not m.alarm.siren_on and sink.alerts == [] and m.status()["state"] == "MONITORING"


def test_after_the_check_in_only_i_am_ok_stops_the_buzzer(cfg, scfg):
    m, sink, player, _ = make_monitor(cfg, scfg, fall={"indicators": {"response_s": 1000}})
    frames = scenario("fall_recover_late", 10)
    drive(m, frames)
    assert first(m, S.CHECK_IN) is not None and first(m, S.RECOVERED) is not None
    s = m.status()
    assert s["state"] == "RECOVERED" and s["siren"] and s["buzzer_latched"]  # the person got up: still on
    assert "I am OK" in s["banner"]["text"]
    m.idle(frames[-1].t + 300)
    assert m.alarm.siren_on  # no time limit
    r = m.cancel("button", frames[-1].t + 301)
    assert r["buzzer_stopped"] and not m.alarm.siren_on and not m.alarm.latched and sink.alerts == []


def test_both_arms_raised_stop_a_latched_buzzer(cfg, scfg):
    m, *_ = make_monitor(cfg, scfg, fall={"indicators": {"response_s": 1000}})
    frames = scenario("fall_recover_late", 10)
    drive(m, frames)
    assert m.alarm.siren_on and m.alarm.latched
    drive(m, raised_arms_frames(frames[-1].t + 0.1, 2.5, 10))
    assert not m.alarm.siren_on and any(e.get("source") == "arms raised" for e in m.log)


def test_buzzer_only_at_alarm_is_a_setting(cfg, scfg):
    m, sink, player, _ = make_monitor(cfg, scfg, alarm={"buzzer_from": "alarm"},
                                      fall={"indicators": {"response_s": 1000}})  # fmt: skip
    frames = scenario("fall_moving", 10)
    drive(m, frames, until=FALL_AT + 12)
    assert m.status()["state"] == "CHECK_IN" and not m.alarm.siren_on and player.calls == []
    drive(m, [f for f in frames if f.t > FALL_AT + 12])
    assert first(m, S.ALARM) is not None and m.alarm.siren_on


def test_spoken_message_pauses_the_buzzer_then_it_resumes(cfg, scfg, tmp_path):
    import wave

    m, _, player, _ = make_monitor(cfg, scfg)
    wav = tmp_path / "msg.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(8000)
        w.writeframes(b"\0\0" * 800)  # 0.1 s
    m.alarm.start_siren(0.0)
    m.player.play(wav)
    m._resume_buzzer_after(wav)
    deadline = time.monotonic() + 3
    while player.calls[-1] != ("play", "siren.wav", True) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert player.calls[-2:] == [("play", "msg.wav", False), ("play", "siren.wav", True)]
    m.alarm.dismiss()
    m._resume_buzzer_after(wav)  # dismissed meanwhile: the buzzer does not come back
    time.sleep(0.6)
    assert player.calls[-1] == ("stop", "", False) and not m.alarm.siren_on


def test_alarm_snapshot_saved_and_attached(cfg, scfg):
    m, sink, *_ = make_monitor(cfg, scfg)
    img = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    drive(m, scenario("fall_still", 3), image=img)
    snap = sink.alerts[0].snapshot
    assert snap and snap.endswith(".jpg") and (scfg.alerts.dir in snap)
    assert m.jpeg() is not None


# ---------------------------------------------------------------------- camera
def test_frame_quality_warnings():
    rng = np.random.default_rng(0)
    scene = np.repeat(np.linspace(40, 220, 640, dtype=np.uint8)[None, :, None], 480, 0).repeat(3, 2)
    assert frame_quality(scene, 35, 8) is None
    assert "dark" in frame_quality(rng.integers(0, 40, (480, 640, 3), dtype=np.uint8), 35, 8)
    assert "blocked" in frame_quality(np.full((480, 640, 3), 120, np.uint8), 35, 8)


def test_latest_frame_drops_old_frames():
    from hbu.live.camera import Frame

    slot = LatestFrame()
    for i in range(5):
        slot.put(Frame(np.zeros((2, 2, 3), np.uint8), float(i), i))
    got = slot.get(timeout=0.01)
    assert got.index == 4 and slot.dropped == 4 and slot.get(timeout=0.01) is None


def test_capture_thread_reconnects():
    img = np.zeros((48, 64, 3), np.uint8)
    cam = FakeCamera([img, img, None, img, img], open_failures=2)
    slot = LatestFrame()
    cap = CaptureThread(cam, slot, time.monotonic, reconnect_min_s=0.01, reconnect_max_s=0.02)
    cap.start()
    got = 0
    deadline = time.monotonic() + 3
    while (got < 2 or cap.reconnects < 1) and time.monotonic() < deadline:
        if slot.get(timeout=0.05) is not None:
            got += 1
    cap.stop()
    assert cam.opens >= 4 and cap.reconnects >= 1 and got >= 1


def test_threaded_monitor_with_fake_camera(cfg, scfg):
    rng = np.random.default_rng(0)
    frames = [rng.integers(60, 200, (120, 160, 3), dtype=np.uint8) for _ in range(30)]
    m, *_ = make_monitor(cfg, scfg)
    m.start(FakeCamera(frames, live=False, fps=30.0), time_scale=3.0)
    try:
        deadline = time.monotonic() + 5
        while m.jpeg() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        s = m.status()
        assert m.jpeg() is not None and s["running"] and s["accelerated"]
        assert any("TEST RUN" in e["text"] for e in s["events"])
    finally:
        m.close()


def test_time_scale_refused_for_webcam(cfg, scfg):
    m, *_ = make_monitor(cfg, scfg)
    with pytest.raises(ValueError, match="video file"):
        m.start(FakeCamera([], live=True), time_scale=10)


def test_video_file_source(tea_sample):
    src = VideoFileSource(tea_sample)
    assert src.open() and src.fps > 0
    ok, img, _ = src.read()
    src.release()
    assert ok and img.ndim == 3


# ---------------------------------------------------------------------- API
@pytest.fixture
def client(cfg, scfg, tmp_path):
    m, sink, player, _ = make_monitor(cfg, scfg)
    app = create_app(cfg, live=m, env_file=tmp_path / "no.env")
    with TestClient(app) as c:
        yield c, m, sink, player


def test_live_api_status_cancel_test_alarm(client):
    c, m, sink, player = client
    s = c.get("/live/status").json()
    assert s["state"] == "MONITORING" and "not a medical device" in s["disclaimer"]
    assert c.post("/live/test-alarm").json()["siren"] is True
    r = c.post("/live/cancel", params={"source": "browser button"}).json()
    assert r["test_alarm_stopped"] and not m.alarm.siren_on


def test_live_api_page_siren_and_errors(client):
    c, *_ = client
    assert "I am OK" in c.get("/live/page").text
    r = c.get("/live/siren.wav")
    assert r.headers["content-type"] == "audio/wav" and r.content[:4] == b"RIFF"
    assert c.post("/live/start", params={"source": "C:/nope/secret.txt"}).status_code == 400
    assert c.post("/alerts/test-email").status_code in (404, 405)  # email was removed


def test_live_api_start_synthetic_and_stop(client):
    c, m, *_ = client
    s = c.post("/live/start", params={"source": "synthetic:stumble", "time_scale": 5}).json()
    assert s["accelerated"] and "SYNTHETIC" in s["source"]
    assert c.post("/live/stop").json()["running"] is False

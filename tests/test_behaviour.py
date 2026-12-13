"""Behaviour layer: context activities, time patterns, smart prompts, records (SYNTHETIC timelines)."""

from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pytest

from hbu.alerts import MockPlayer, MockSink
from hbu.app import dashboard as dash
from hbu.live.behaviour import (
    BehaviourMonitor,
    DayRecord,
    SeenObject,
    compare_with_usual,
    context_activity,
    prompt_text,
)
from hbu.live.monitor import LiveMonitor
from hbu.pose.estimator import MockPoseEstimator
from hbu.safety.config import BehaviourCfg, load_safety_config
from hbu.schemas import BBox, PersonState

BASE = datetime(2026, 12, 14, 9, 0).timestamp()  # a Monday, 09:00 local time


def person(wrist=(300.0, 300.0), nose=(300.0, 120.0), pid=1) -> PersonState:
    kps = np.zeros((17, 3))
    kps[:, 2] = 0.9
    kps[:, 0], kps[:, 1] = 300.0, 250.0
    kps[0, :2] = nose
    kps[9, :2] = kps[10, :2] = wrist
    return PersonState(pid, BBox(200, 100, 400, 500), pose=kps)  # 400 px tall


def run(bm: BehaviourMonitor, start: float, end: float, body: str, step: float = 1.0, move: bool = False, **kw):
    t = start
    while t < end:
        wrist = (300.0 + (120.0 if move and int(t) % 2 else 0.0), 300.0)
        persons = [] if body == "away" else [person(wrist=wrist, **kw)]
        bm.update(t, persons, {1: body} if persons else {})
        t += step
    return t


def monitor(tmp_path, clock_t, **over) -> tuple[BehaviourMonitor, list[str], list[tuple]]:
    said: list[str] = []
    notes: list[tuple] = []
    bcfg = BehaviourCfg(**over)
    bm = BehaviourMonitor(bcfg, tmp_path / "records", say=said.append, wall=lambda: BASE + clock_t[0])
    return bm, said, notes


class Clock:
    """Wall clock that follows the monitor time t (BASE + t)."""

    def __init__(self) -> None:
        self.t = [0.0]


# ---------------------------------------------------------------------- context activities
def test_context_from_objects_near_the_hands():
    cfg = BehaviourCfg()
    p = person(wrist=(300, 300))
    phone = SeenObject("cell phone", 0.8, BBox(290, 290, 320, 330), 0.0)
    laptop = SeenObject("laptop", 0.8, BBox(250, 310, 380, 400), 0.0)
    far = SeenObject("laptop", 0.8, BBox(600, 300, 700, 400), 0.0)
    assert context_activity(p, "sitting", [phone], cfg) == "using_phone"
    assert context_activity(p, "sitting", [laptop], cfg) == "working_at_computer"
    assert context_activity(p, "sitting", [far], cfg) == "sitting"
    assert context_activity(p, "walking", [phone], cfg) == "walking"  # moving: the body action stays
    at_ear = person(wrist=(500, 500), nose=(300, 120))
    assert context_activity(at_ear, "standing", [SeenObject("cell phone", 0.7, BBox(300, 110, 330, 150), 0)], cfg) == (
        "using_phone"
    )


# ---------------------------------------------------------------------- smart prompts
def test_sitting_reminder_repeats_and_a_break_resets(tmp_path):
    clock = Clock()
    bm, said, _ = monitor(tmp_path, clock.t, sit_break_min=45, repeat_min=20, inactivity_min=0)
    bm.wall = lambda: BASE + clock.t[0]
    t = 0.0
    while t < 66 * 60:
        clock.t[0] = t
        bm.update(t, [person()], {1: "sitting"})
        t += 5.0
    assert len(said) == 2 and "sitting for 45 minutes" in said[0] and "65 minutes" in said[1]
    while t < 67 * 60 + 70:  # stands up for more than a minute: the stretch ends
        clock.t[0] = t
        bm.update(t, [person()], {1: "standing"})
        t += 5.0
    assert bm.status()["sitting_min"] == 0


def test_work_and_phone_reminders_use_context_wording(tmp_path):
    bm, said, _ = monitor(tmp_path, [0.0], work_break_min=50, sit_break_min=0, inactivity_min=0)
    bm.on_objects(0.0, [SeenObject("laptop", 0.9, BBox(250, 310, 380, 400), 0.0)])
    t = 0.0
    while t < 51 * 60:
        if int(t) % 6 == 0:  # the scan keeps seeing the laptop
            bm.on_objects(t, [SeenObject("laptop", 0.9, BBox(250, 310, 380, 400), t)])
        bm.update(t, [person()], {1: "sitting"})
        t += 3.0
    assert len(said) == 1 and "computer for 50 minutes" in said[0] and "rest your eyes" in said[0]
    assert bm.status()["activity"] == "working_at_computer"
    assert "it is getting late" in prompt_text("working", 50, 0, 22)
    assert "phone for 30 minutes" in prompt_text("phone", 30, 0, 10)


def test_no_reminders_at_night_during_a_routine_or_a_fall_check(tmp_path):
    for over, attr in (({"quiet_hours": ["00:00", "23:59"]}, None), ({}, "busy"), ({}, "quiet")):
        bm, said, _ = monitor(tmp_path, [0.0], sit_break_min=1, **over)
        if attr == "busy":
            bm.busy = lambda: True  # a routine is running
        if attr == "quiet":
            bm.quiet = lambda: False  # a fall episode / siren / test alarm
        run(bm, 0, 180, "sitting", step=2.0)
        assert said == [], (over, attr)


def test_prolonged_inactivity_check_then_dashboard_note(tmp_path):
    bm, said, notes = monitor(tmp_path, [0.0], inactivity_min=30, inactivity_response_s=120)
    t = run(bm, 0, 30 * 60 + 10, "sitting", step=5.0)
    assert len(said) == 1 and "not moved for 30 minutes" in said[0] and notes == []
    t = run(bm, t, t + 130, "sitting", step=5.0)
    assert bm.status()["notes"][-1]["kind"] == "inactivity_concern"
    run(bm, t, t + 10, "sitting", step=1.0, move=True)  # moves again: resolved, timers restart
    assert bm.status()["notes"][-1]["kind"] == "inactivity_resolved" and bm.status()["still_min"] == 0


def test_moving_person_is_not_inactive(tmp_path):
    bm, said, _ = monitor(tmp_path, [0.0], inactivity_min=5, sit_break_min=0)
    run(bm, 0, 10 * 60, "sitting", step=1.0, move=True)
    assert said == [] and bm.status()["still_min"] == 0


# ---------------------------------------------------------------------- records
def test_records_only_when_persisting(tmp_path):
    bm, _, _ = monitor(tmp_path, [0.0], save_every_s=10)
    run(bm, 0, 120, "walking", step=1.0)
    bm.close()
    assert not (tmp_path / "records").exists()  # tests, samples and evaluation never write records
    st = bm.status()["today"]
    assert st["minutes"]["walking"] == pytest.approx(2.0, abs=0.05) and st["active_min"] == pytest.approx(2.0, abs=0.05)

    bm2, _, _ = monitor(tmp_path, [0.0], save_every_s=10)
    bm2.set_persist(True)
    run(bm2, 0, 60, "sitting", step=1.0)
    run(bm2, 60, 90, "away", step=1.0)
    bm2.close()
    files = list((tmp_path / "records").glob("activity_*.json"))
    assert [f.name for f in files] == ["activity_2026-12-14.json"]
    rec = json.loads(files[0].read_text(encoding="utf-8"))
    assert rec["seconds"]["sitting"] == pytest.approx(60, abs=1.5) and rec["seconds"]["away"] == pytest.approx(
        30, abs=1
    )
    assert sum(rec["seen_by_hour"]) == pytest.approx(60, abs=1.5)  # time away is not "monitored"
    assert "image" not in files[0].read_text(encoding="utf-8")
    assert bm2.history(7)[-1]["date"] == "2026-12-14"


def test_less_active_than_usual_needs_a_baseline():
    cfg = BehaviourCfg(min_baseline_days=3, min_monitored_h=2)

    def day(date, active_h, seen_h):
        d = DayRecord(date)
        for h in range(8, 12):
            d.seen_by_hour[h] = 3600 * seen_h / 4
            d.active_by_hour[h] = 3600 * active_h / 4
        return d

    usual = [day(f"2026-12-0{i}", 2.0, 4.0) for i in range(1, 5)]  # active half of the time
    low = day("2026-12-14", 0.6, 4.0)
    note = compare_with_usual(low, usual, 12, cfg)
    assert note and "Less active than usual" in note and "15%" in note and "50%" in note
    assert compare_with_usual(day("2026-12-14", 1.8, 4.0), usual, 12, cfg) is None  # normal day
    assert compare_with_usual(low, usual[:2], 12, cfg) is None  # too few previous days
    assert compare_with_usual(day("2026-12-14", 0.2, 1.0), usual, 12, cfg) is None  # camera mostly off


# ---------------------------------------------------------------------- inside the live monitor
@pytest.fixture
def scfg(cfg, tmp_path):
    return load_safety_config(cfg.path(cfg.safety_file)).updated(
        {"alerts": {"dir": str(tmp_path / "alerts")}, "actions": {"mode": "rules"}}
    )


def test_live_monitor_reports_behaviour_and_logs_prompts(cfg, scfg, tmp_path):
    s = scfg.updated({"behaviour": {"sit_break_min": 1, "records_dir": str(tmp_path / "rec")}})
    m = LiveMonitor(cfg, s, estimator=MockPoseEstimator([]), player=MockPlayer(), sinks=[MockSink()],
                    speak=lambda _: None, wall=lambda: BASE)  # fmt: skip
    m.behaviour.on_objects(0.0, [SeenObject("cell phone", 0.8, BBox(290, 290, 320, 330), 0.0)])
    m.process(None, 0.0, [person()])
    m.person_actions = {1: "sitting"}
    m.behaviour.update(0.5, [person()], {1: "sitting"})
    st = m.status()
    assert st["behaviour"]["enabled"] and st["behaviour"]["activity"] == "using_phone"
    assert st["persons"] == [] or "activity" in st["persons"][0]
    for i in range(1, 80):
        m.behaviour.update(i * 1.0, [person()], {1: "sitting"})
    assert any(e["kind"] == "prompt" for e in m.log)
    assert not (tmp_path / "rec").exists()  # process() without a live camera: nothing written
    m.close()


def test_fall_episode_silences_behaviour_prompts(cfg, scfg):
    from hbu.synthetic.skeleton import scenario as skeleton

    m = LiveMonitor(cfg, scfg.updated({"behaviour": {"sit_break_min": 0.1}}), estimator=MockPoseEstimator([]),
                    player=MockPlayer(), sinks=[MockSink()], speak=lambda _: None, wall=lambda: BASE)  # fmt: skip
    for f in skeleton("fall_still", 10):
        if f.t > 25:
            break
        m.process(None, f.t, [] if f.keypoints is None else [PersonState(1, f.bbox, pose=f.keypoints)])
    assert not m.fall_quiet()
    before = [e for e in m.log if e["kind"] == "prompt"]
    for i in range(30):
        m.behaviour.update(26 + i, [person()], {1: "sitting"})
    assert [e for e in m.log if e["kind"] == "prompt"] == before
    m.close()


def test_api_behaviour_routes(cfg, scfg, tmp_path):
    from fastapi.testclient import TestClient

    from hbu.app.api import create_app

    m = LiveMonitor(cfg, scfg, estimator=MockPoseEstimator([]), player=MockPlayer(), sinks=[MockSink()],
                    speak=lambda _: None)  # fmt: skip
    with TestClient(create_app(cfg, live=m, env_file=tmp_path / "none.env")) as c:
        b = c.get("/behaviour/status").json()
        assert b["enabled"] and {"sitting_min", "working_min", "phone_min", "still_min", "today"} <= set(b)
        h = c.get("/behaviour/history", params={"days": 7}).json()
        assert h["saved"] is False and len(h["days"]) == 1
    m.close()


# ---------------------------------------------------------------------- dashboard helpers
def test_behaviour_card_and_history_rows():
    b = {"enabled": True, "sitting_min": 47.2, "working_min": 0, "phone_min": 12, "still_min": 1,
         "today": {"active_min": 80, "monitored_min": 300}, "quiet_hours": False,
         "prompts": [{"time": "10:45:00", "text": "Time to stand <up>"}],
         "notes": [{"time": "11:00:00", "text": "Less active than usual"}]}  # fmt: skip
    html = dash.behaviour_html(b)
    assert "47 min" in html and "Time to stand &lt;up&gt;" in html and "Less active" in html
    assert dash.behaviour_html({"enabled": False}) == ""
    day = DayRecord("2026-12-14", {"walking": 600, "sitting": 1200, "using_phone": 300})
    day.seen_by_hour[9] = 2100
    day.active_by_hour[9] = 600
    day.events = [{"kind": "prompt"}, {"kind": "less_active"}]
    row = dash.history_rows([day.to_dict()])[0]
    assert row["Active (walking, standing)"] == 10 and row["Sitting"] == 20 and row["On the phone"] == 5
    assert row["Active share"] == "29%" and row["Reminders"] == 1 and row["Notes"] == 1
    assert len(dash.HISTORY_COLOURS) == len(dash.HISTORY_GROUPS)

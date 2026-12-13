"""The client dashboard: every state of the status card, chips, checklist, health strip and event
log (pure functions), WCAG AA colour contrast, and the real Streamlit app (AppTest) with the
local API faked: monitoring, check-in, alarm, no camera, routine running,
routine complete."""

from __future__ import annotations

import copy

import pytest

from hbu.app import dashboard as dash

BASE = {
    "state": "MONITORING", "countdown_s": None, "next_step": None, "running": True, "wanted": True,
    "camera": "ok", "warnings": [], "test": False, "siren": False,
    "persons": [{"person_id": 0, "state": "MONITORING", "action": "sitting", "indicators": []}],
    "fps": {"processed": 8.2, "process_ms": 110, "dropped": 3},
    "alerts": {"sinks": []},
    "events": [{"n": i, "t": i, "time": f"10:00:{i:02d}", "kind": "info", "text": f"event {i}"} for i in range(12)],
    "task": {"running": False, "routine": None,
             "routines": {"make_tea": "Make tea", "brush_teeth": "Brush teeth",
                          "take_medicine_reminder": "Take medicine"}},
    "banner": {"text": "", "level": "none"}, "messages": [],
}  # fmt: skip
TEA_STEPS = [
    {"step_id": "pour", "title": "Pour hot water", "status": "done", "optional": False},
    {"step_id": "add_tea", "title": "Add tea", "status": "current", "optional": False},
    {"step_id": "add_sugar", "title": "Add sugar or milk", "status": "upcoming", "optional": True},
]


def state(**over):
    s = copy.deepcopy(BASE)
    for k, v in over.items():
        s[k] = v
    return s


HISTORY_DAY = {
    "date": "2026-12-14",
    "seconds": {"walking": 1800, "sitting": 5400, "working_at_computer": 3000, "using_phone": 600},
    "active_by_hour": [0.0] * 9 + [1800.0] + [0.0] * 14,
    "seen_by_hour": [0.0] * 9 + [3600.0, 3600.0, 3600.0, 1200.0] + [0.0] * 11,
    "events": [{"time": "10:45:00", "kind": "prompt", "text": "You have been sitting for 45 minutes."}],
}
BEHAVIOUR = {"enabled": True, "activity": "working_at_computer", "sitting_min": 47.0, "working_min": 40.0,
             "phone_min": 0.0, "still_min": 0.5, "today": {"active_min": 30, "monitored_min": 200},
             "quiet_hours": False, "prompts": [{"time": "10:45:00", "text": "Time to stand up and stretch."}],
             "notes": []}  # fmt: skip


def running_task(finished=False):
    steps = [dict(x, status="done") for x in TEA_STEPS] if finished else TEA_STEPS
    return {**BASE["task"], "running": True, "routine": "make_tea", "title": "Make tea",
            "task": {"task_id": "make_tea", "title": "Make tea", "steps": steps, "finished": finished, "issues": []},
            "finished": finished, "next_instruction": None if finished else "Next: stir the tea with the spoon.",
            "issues": [], "messages": [], "hand_object": "holding cup", "paused": False, "fps": 3.1}  # fmt: skip


# ---------------------------------------------------------------------- pure presentation
@pytest.mark.parametrize(
    "status,kind,title",
    [
        (state(), "ok", "MONITORING"),
        (state(state="CHECK_IN", countdown_s=18.0, next_step="pre-alarm"), "info", "CHECK-IN"),
        (state(state="POSSIBLE_FALL"), "warn", "POSSIBLE FALL"),
        (state(state="PRE_ALARM", countdown_s=12.0, next_step="alarm"), "warn", "PRE-ALARM"),
        (state(state="ALARM"), "alarm", "ALARM"),
        (state(running=False, wanted=False), "off", "PAUSED"),
        (state(running=False, wanted=True), "off", "NO CAMERA"),
        (state(camera="reconnecting"), "off", "NO CAMERA"),
        (None, "off", "NO CONNECTION"),
    ],
)
def test_status_card_for_each_state(status, kind, title):
    v = dash.view(status)
    assert (v.kind, v.title) == (kind, title)
    html = dash.hero_html(v)
    assert title in html and v.icon in html  # never colour alone: icon and words too


def test_alarm_card_pulses_and_shows_the_countdown():
    v = dash.view(state(state="PRE_ALARM", countdown_s=12.4, next_step="alarm"))
    assert v.countdown == "alarm in 12 s" and "Next: alarm in 12 s" in dash.hero_html(v)
    assert "hbu-pulse" in dash.hero_html(dash.view(state(state="ALARM")))
    assert "prefers-reduced-motion" in dash.CSS


def test_a_fall_episode_wins_over_camera_problems():
    v = dash.view(state(state="PERSON_LOST", camera="reconnecting", countdown_s=20.0, next_step="alarm"))
    assert v.title == "PERSON NOT VISIBLE" and v.kind == "warn"


def test_chips_show_injury_indicators_only_when_present():
    plain = dash.chips_html(state())
    assert "Body:</b> sitting" in plain and "Possible injury sign" not in plain
    hurt = state(state="CHECK_IN")
    hurt["persons"][0]["indicators"] = ["hand held to the chest"]
    assert "Possible injury sign:</b> hand held to the chest" in dash.chips_html(hurt)
    with_task = state(task=running_task())
    assert "Hands:</b> holding cup" in dash.chips_html(with_task)


def test_checklist_marks_done_current_upcoming_optional():
    html = dash.checklist_html(running_task()["task"])
    assert 'class="hbu-done"' in html and "✓" in html and 'class="hbu-current"' in html and "▶" in html
    assert 'class="hbu-upcoming"' in html and "(optional)" in html and "(now)" in html
    assert "Routine complete" in dash.checklist_html(running_task(finished=True)["task"])


def test_event_log_newest_first_and_limited():
    rows = dash.event_rows(BASE["events"], 8)
    assert len(rows) == 8 and rows[0]["text"] == "event 11" and rows[0]["time"] == "10:00:11"
    assert len(dash.event_rows(BASE["events"], None)) == 12
    alarm = dash.event_rows([{"kind": "state", "state": "ALARM", "text": "alarm", "time": "t"}])
    assert alarm[0]["kind"] == "alarm" and alarm[0]["text"].startswith("ALARM")


def test_health_strip_has_no_email():
    labels = [c[0] for c in dash.health(state())]
    assert labels == ["Camera", "Speed"]


def _luminance(hex_colour: str) -> float:
    rgb = [int(hex_colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


@pytest.mark.parametrize("kind", list(dash.PALETTE))
def test_palette_meets_wcag_aa(kind):
    fg, bg = dash.PALETTE[kind]
    a, b = sorted((_luminance(fg), _luminance(bg)), reverse=True)
    assert (a + 0.05) / (b + 0.05) >= 4.5


# ---------------------------------------------------------------------- the real app (AppTest)
def run_app(monkeypatch, status, task_status=None, tab="Live monitor"):
    from streamlit.testing.v1 import AppTest

    import hbu.app.ui as ui

    routines = {
        "make_tea": {"title": "Make tea", "steps": [{"id": "pour", "title": "Pour hot water", "optional": False}]}
    }

    def fake(method, path, **params):
        if path == "/live/status":
            return status
        if path == "/task/status":
            return task_status or status.get("task")
        if path == "/task/routines":
            return routines
        if path == "/setup/system-check":
            return {"warnings": [], "time": None}
        if path == "/behaviour/history":
            return {"saved": True, "days": [HISTORY_DAY]}
        return {}

    monkeypatch.setattr(ui, "live_call", fake)
    at = AppTest.from_file("../src/hbu/app/client_ui.py", default_timeout=60)
    at.session_state["main_tab"] = tab
    return at.run()


def markdown(at) -> str:
    return "\n".join(m.value for m in at.markdown)


@pytest.mark.parametrize(
    "status,expect",
    [
        (state(), ["MONITORING", "Everything looks normal", "Camera:</b> ok"]),
        (state(state="CHECK_IN", countdown_s=18.0, next_step="pre-alarm"), ["CHECK-IN", "warning in 18 s"]),
        (state(state="ALARM"), ["ALARM", "Alarm sounding"]),
        (state(running=False, wanted=True, camera="stopped"), ["NO CAMERA"]),
        (state(task=running_task()), ["Next: stir the tea with the spoon.", "hbu-current", "Hands:</b> holding cup"]),
        (state(task=running_task(finished=True)), ["Routine complete"]),
        (state(behaviour=BEHAVIOUR), ["47 min", "Time to stand up and stretch."]),
    ],
)
def test_app_live_tab_states(monkeypatch, status, expect):
    at = run_app(monkeypatch, status)
    assert not at.exception, at.exception
    text = markdown(at)
    for e in expect:
        assert e in text, e
    labels = [b.label for b in at.button]
    assert {"I am OK", "Test alarm"} <= set(labels) and not any("email" in lbl.lower() for lbl in labels)
    assert ("I AM OK" in labels) == (status["state"] == "ALARM")


def test_setup_wizard_has_no_email_step(monkeypatch):
    at = run_app(monkeypatch, state(), tab="Setup")
    assert not at.exception
    assert [o for o in at.radio[0].options] == ["1 Camera", "2 Sound", "3 Person and timers", "4 Check"]


@pytest.mark.parametrize("tab", ["Task assistant", "History", "Upload and results", "Setup", "System check", "Help"])
def test_app_other_tabs_render(monkeypatch, tab):
    at = run_app(monkeypatch, state(task=running_task()), tab=tab)
    assert not at.exception, at.exception
    assert [t.label for t in at.tabs] == ["Live monitor", "Task assistant", "History", "Upload and results",
                                          "Setup", "System check", "Help"]  # fmt: skip
    if tab == "History":
        assert at.dataframe and "Activity history" in [h.value for h in at.subheader]
    if tab == "Help":
        assert "How to cancel an alarm" in markdown(at) and "Brush teeth" in markdown(at)

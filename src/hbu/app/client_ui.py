"""Client app (what the installed "HBU Fall Monitor" shortcut opens at http://localhost:8501).

One dashboard, light theme, large text and buttons. Tabs: Live monitor (camera, status,
task checklist, event log), Task assistant (Make tea, Brush teeth, Take medicine), Upload
and results (the offline analysis flow), Setup (first-run wizard: camera with live preview,
speakers, names, timers, system check, auto-start), History, System check,
Help. Only the open tab runs (lazy tabs), so hidden tabs never poll or open the camera.

Talks to the local API on 127.0.0.1 (port 8000 unless HBU_API_PORT says otherwise). The fall alarm always
has priority: the task assistant pauses during any fall check.
"""

from __future__ import annotations

import base64
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hbu.app import dashboard as dash  # noqa: E402
from hbu.app.settings_store import (  # noqa: E402
    client_state,
    save_client_state,
    save_local_settings,
    set_autostart,
    validate_timers,
)
from hbu.app.ui import live_api, live_call  # noqa: E402
from hbu.config import PROJECT_ROOT, load_config  # noqa: E402
from hbu.safety.config import safety_config  # noqa: E402

DISCLAIMER = (
    "Assistive aid, not a medical device: it can miss falls or raise false alarms, needs the whole body "
    "in view, and needs the consent of anyone filmed. No video is recorded; one snapshot is kept at an alarm."
)
STEPS = ["1 Camera", "2 Sound", "3 Person and timers", "4 Check"]
TABS = ["Live monitor", "Task assistant", "History", "Upload and results", "Setup", "System check", "Help"]
ROUTINE_ORDER = ["make_tea", "brush_teeth", "take_medicine_reminder"]


@st.cache_resource
def cfg():
    return load_config()


def launcher_target() -> tuple[Path, Path, str]:
    """What the auto-start shortcut runs (the installed venv's pythonw)."""
    pyw = PROJECT_ROOT.parent / "venv" / "Scripts" / "pythonw.exe"
    if not pyw.is_file():
        pyw = Path(sys.executable).with_name("pythonw.exe")
    return pyw, PROJECT_ROOT, "-m hbu.app.launcher"


def routine_titles(status: dict | None) -> dict[str, str]:
    titles = ((status or {}).get("task") or {}).get("routines") or {}
    if not titles:
        from hbu.live.task_lane import routine_titles as load

        titles = load(cfg())
    ordered = [r for r in ROUTINE_ORDER if r in titles] + [r for r in titles if r not in ROUTINE_ORDER]
    return {r: titles[r] for r in ordered}


# ---------------------------------------------------------------------- live monitor
def tab_live() -> None:
    if not client_state(cfg()).get("setup_done"):
        st.info("Finish the Setup tab first: monitoring starts when setup is done.")
    live_dashboard()
    with st.expander("Sound and keyboard in this browser"):
        st.caption("This computer plays the siren and the voice. Click 'Enable sound' to also hear them in "
                   "this browser; with that box focused, the c key or Space also means 'I am OK'.")  # fmt: skip
        st.iframe(f"{live_api()}/live/page?mode=sound", height=90)
    st.caption(DISCLAIMER)


@st.fragment(run_every=1.0)
def live_dashboard() -> None:
    s = live_call("GET", "/live/status")
    v = dash.view(s)
    task = (s or {}).get("task") or {}
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown(
            f'<div class="hbu-card"><img src="{live_api()}/live/stream" alt="Live camera with skeleton '
            f'and status (not recorded)"></div>',
            unsafe_allow_html=True,
        )
        caption = task.get("next_instruction") if task.get("running") else None
        if task.get("finished"):
            caption = "Routine complete."
        if task.get("paused"):
            caption = "Task assistant paused while the fall check is running."
        if caption:
            st.markdown(
                f'<div class="hbu-caption" aria-live="polite">{dash.esc(caption)}</div>', unsafe_allow_html=True
            )
        health_strip(s)
    with right:
        st.markdown(dash.hero_html(v), unsafe_allow_html=True)
        big = v.kind == "alarm" and not (s or {}).get("test")  # a very large I AM OK during an alarm
        if big and st.button("I AM OK", key="iamok_big", type="primary", width="stretch"):
            live_call("POST", "/live/cancel", source="dashboard button")
        st.markdown(dash.chips_html(s), unsafe_allow_html=True)
        task_card(s)
        behaviour = (s or {}).get("behaviour") or {}
        if behaviour.get("enabled"):
            st.markdown("**Behaviour**")
            st.markdown(dash.behaviour_html(behaviour), unsafe_allow_html=True)
        b1, b2 = st.columns([1.4, 1])
        if b1.button("I am OK", key="iamok", type="primary", width="stretch", icon="✋", shortcut="space"):
            live_call("POST", "/live/cancel", source="dashboard button")
        if b2.button("Test alarm", key="test_alarm", width="stretch", icon="🔔", wrap=True):
            live_call("POST", "/live/test-alarm")
        if s and not s.get("running"):
            st.button("Resume monitoring", key="resume", width="stretch", on_click=resume)
        event_log(s)


def resume() -> None:
    live_call("POST", "/setup/reload", start="true")


def health_strip(s: dict | None) -> None:
    chips = dash.health(s)
    cols = st.columns(len(chips))
    for col, (label, value, kind, icon) in zip(cols, chips, strict=True):
        with col:
            st.markdown(dash.chip(label, value, kind, icon), unsafe_allow_html=True)


def task_card(s: dict | None) -> None:
    task = (s or {}).get("task") or {}
    titles = routine_titles(s)
    st.markdown("**Task assistant**")
    current = task.get("routine") if task.get("running") else None
    pick = st.segmented_control(
        "Routine", list(titles), format_func=lambda r: titles[r], default=current or list(titles)[0],
        key="routine_pick", label_visibility="collapsed",
    )  # fmt: skip
    c1, c2 = st.columns(2)
    if c1.button("Start routine", key="start_routine", width="stretch", disabled=pick is None):
        live_call("POST", "/task/start", routine=pick)
    if c2.button("Stop routine", key="stop_routine", width="stretch", disabled=not task.get("running")):
        live_call("POST", "/task/stop")
    if task.get("running"):
        st.markdown(dash.checklist_html(task.get("task")), unsafe_allow_html=True)
        for line in dash.issue_lines(task.get("issues", [])):
            st.warning(line)
        if task.get("slow_warning"):
            st.caption(task["slow_warning"])
    else:
        st.caption("No routine running. Choose one and press Start routine.")


def event_log(s: dict | None) -> None:
    events = (s or {}).get("events", [])
    st.markdown("**Event log**")
    if not events:
        st.caption("No events yet.")
        return
    st.markdown(dash.events_html(dash.event_rows(events, 8)), unsafe_allow_html=True)
    if len(events) > 8:
        with st.expander(f"Show all {len(events)} events"):
            st.markdown(dash.events_html(dash.event_rows(events, None)), unsafe_allow_html=True)


# ---------------------------------------------------------------------- history
def tab_history() -> None:
    st.subheader("Activity history")
    st.caption(
        "Minutes per activity per day, reminders and notes. Only labels and durations are kept "
        "(one small file per day in the records folder), never pictures; only while the live camera "
        "monitors. Activity recognition can be wrong: use this to notice changes, not as a diagnosis."
    )
    days = st.segmented_control("Period", [7, 14, 30], default=7, format_func=lambda d: f"{d} days", key="hist_days")
    r = live_call("GET", "/behaviour/history", days=days or 7)
    if r is None:
        return
    if not r.get("saved"):
        st.info("Records are saved while the live camera is monitoring (not for sample videos or tests).")
    rows = dash.history_rows(r.get("days", []))
    if not rows or not any(row["Monitored (min)"] for row in rows):
        st.caption("No activity recorded yet.")
        return
    import pandas as pd

    df = pd.DataFrame(rows).set_index("Day")
    groups = list(dash.HISTORY_GROUPS)
    st.bar_chart(df[groups], color=dash.HISTORY_COLOURS, y_label="minutes", x_label="day", stack=True)
    st.dataframe(df, width="stretch")  # the table view: exact numbers, readable without colour
    events = [{"Day": d["date"], **e} for d in r.get("days", []) for e in d.get("events", [])]
    if events:
        with st.expander(f"Reminders and notes ({len(events)})"):
            st.dataframe(
                pd.DataFrame(events)[["Day", "time", "kind", "text"]].iloc[::-1], width="stretch", hide_index=True
            )


# ---------------------------------------------------------------------- task assistant
def tab_tasks() -> None:
    st.subheader("Task assistant")
    st.caption("Follows Make tea, Brush teeth or Take medicine step by step on the same camera as the fall "
               "monitor. The fall alarm always has priority.")  # fmt: skip
    s = live_call("GET", "/task/status")
    titles = routine_titles({"task": s} if s else None)
    routines = live_call("GET", "/task/routines") or {}
    running = bool(s and s.get("running"))
    choice = st.selectbox("Routine", list(titles), format_func=lambda r: titles[r], key="task_choice")
    if routines.get(choice):
        steps = routines[choice]["steps"]
        st.markdown("Steps: " + " → ".join(f"{x['title']}{' (optional)' if x['optional'] else ''}" for x in steps))
    c1, c2 = st.columns(2)
    if c1.button("Start on the live camera", key="task_start", type="primary", width="stretch"):
        live_call("POST", "/task/start", routine=choice)
        st.rerun()
    if c2.button("Stop", key="task_stop", width="stretch", disabled=not running):
        live_call("POST", "/task/stop")
        st.rerun()
    if running:
        task_progress()
    st.divider()
    sample_runner(choice)


@st.fragment(run_every=1.0)
def task_progress() -> None:
    s = live_call("GET", "/task/status") or {}
    if not s.get("running"):
        return
    st.markdown(dash.checklist_html(s.get("task")), unsafe_allow_html=True)
    if s.get("next_instruction") and not s.get("finished"):
        st.markdown(f'<div class="hbu-caption">{dash.esc(s["next_instruction"])}</div>', unsafe_allow_html=True)
    if s.get("paused"):
        st.info(s.get("pause_reason") or "Paused while the fall check is running.")
    issues = dash.issue_lines(s.get("issues", []))
    if issues:
        st.markdown("**Issues**")
        for line in issues:
            st.warning(line)
    if s.get("messages"):
        st.markdown("**Guidance (newest first)**")
        for m in reversed(s["messages"]):
            st.write(f"`{m['t']:6.1f}s` {m['text']}")


def sample_runner(routine: str) -> None:
    from hbu.app.service import ensure_samples
    from hbu.app.ui import run_remote, show_checklist
    from hbu.synthetic import sample_names, scenario_task, split_sample

    st.markdown("**Try it on a sample video** (SYNTHETIC scene, simulated perception)")
    samples = [n for n in sample_names() if scenario_task(split_sample(n)[0]) == routine]
    if not samples:
        st.caption("No sample for this routine.")
        return
    sample = st.selectbox("Sample", samples, key="task_sample", format_func=lambda n: n.replace("_", " "))
    if st.button("Run the routine on this sample", key="run_sample"):
        st.session_state["task"] = routine
        try:
            run_remote(ensure_samples(cfg(), (sample,))[sample], live_api(), sample)
        except Exception as exc:  # show any failure in the UI
            st.error(f"Could not run the sample: {type(exc).__name__}: {exc}")
    res = st.session_state.get("result")
    if res:
        show_checklist(res["data"].get("task"))
        fb = res["data"].get("feedback", [])
        if fb:
            st.markdown("**What the assistant said**")
            for f in fb:
                st.write(f"`{f['timestamp']:5.1f}s` {f['text']}")


# ---------------------------------------------------------------------- upload and results
def tab_upload_results() -> None:
    from hbu.app.ui import tab_results, tab_upload

    tab_upload()
    st.divider()
    tab_results()


# ---------------------------------------------------------------------- wizard
def step_camera() -> None:
    st.markdown("**Choose the camera.** The whole body of the person must be visible when they stand "
                "and when they lie on the floor (see Help > Camera placement).")  # fmt: skip
    st.caption("Finding cameras and the preview pause monitoring until you press 'Use this camera'.")
    if st.button("Find cameras and show the preview", key="find_cams"):
        r = live_call("GET", "/setup/cameras")
        st.session_state["cams"] = r["cameras"] if r else []
    if "cams" not in st.session_state:
        return
    cams = st.session_state["cams"]
    if not cams:
        st.error("No camera found. Plug in the webcam, close other apps using it, check Windows camera privacy.")
        return
    current = safety_config(cfg()).live.camera_index
    idx = st.selectbox(
        "Camera", cams, index=cams.index(current) if current in cams else 0, format_func=lambda i: f"Camera {i}"
    )
    st.session_state["cam_choice"] = idx
    preview(idx)
    if st.button("Use this camera", type="primary", key="use_cam"):
        save_local_settings(cfg(), {"live": {"camera_index": int(idx)}})
        live_call("POST", "/setup/release")
        st.session_state.pop("cams", None)  # stops the preview
        if client_state(cfg()).get("setup_done"):
            live_call("POST", "/setup/reload", start="true")
        st.session_state["step"] = 1
        st.rerun()


@st.fragment(run_every=1.5)
def preview(idx: int) -> None:
    r = live_call("GET", "/setup/preview", index=idx)
    if not r:
        return
    if r["image"]:
        st.image(base64.b64decode(r["image"]), width="stretch")
    if r["whole_body"]:
        st.success("Whole body visible.")
    elif r["people"] == 0:
        st.warning("Nobody seen: stand where you usually are, 2-4 m from the camera.")
    else:
        st.warning(f"Not fully visible: {', '.join(r['missing'])}. Move the camera higher or further away.")
    if r["quality"]:
        st.warning(r["quality"])


def step_speakers() -> None:
    st.markdown("**Test the speakers.** The alarm siren and the voice play on this computer.")
    if st.button("Play test sound (2 s siren, then a voice)", key="sound"):
        r = live_call("POST", "/setup/test-sound")
        audio = (r or {}).get("audio")
        if audio and audio["muted"]:
            st.error("The speakers are muted: unmute them and test again.")
        elif audio and audio["volume"] < 0.3:
            st.warning(f"Volume is low ({int(audio['volume'] * 100)} %): turn it up.")
    heard = st.checkbox("I heard the siren and the voice clearly", key="heard")
    if heard and st.button("Next", type="primary", key="next_sound"):
        st.session_state["step"] = 2
        st.rerun()


def step_person() -> None:
    s = safety_config(cfg())
    st.markdown("**Who is monitored, where, and how fast to alert.**")
    name = st.text_input("Person's name (used in alerts)", value=s.alerts.person_name)
    room = st.text_input("Room / camera name", value=s.alerts.camera_name)
    tl = s.fall.timeline
    c1, c2, c3 = st.columns(3)
    check_in = c1.number_input("Check-in after (s)", 1, 600, int(tl.check_in_s))
    pre = c2.number_input("Warning after (s)", 1, 600, int(tl.pre_alarm_s))
    alarm = c3.number_input("Alarm after (s)", 1, 600, int(tl.alarm_s))
    st.caption("Measured from the fall. Defaults 10 / 30 / 60 s. A possible injury sign (no movement, a hand "
               "held to the chest, ...) halves them.")  # fmt: skip
    err = validate_timers(check_in, pre, alarm)
    if err:
        st.error(err)
    elif st.button("Save and next", type="primary", key="save_person"):
        save_local_settings(cfg(), {
            "alerts": {"person_name": name.strip() or "the person", "camera_name": room.strip() or "Living room"},
            "fall": {"timeline": {"check_in_s": float(check_in), "pre_alarm_s": float(pre), "alarm_s": float(alarm)}},
        })  # fmt: skip
        st.session_state["step"] = 3
        st.rerun()


def step_finish() -> None:
    st.markdown("**System check and start.** Measures the speed of this PC with your camera and picks a safe "
                "setting; checks light, sound, sleep and camera privacy (about 30 s).")  # fmt: skip
    idx = safety_config(cfg()).live.camera_index
    if st.button("Run system check", key="run_check"):
        with st.spinner("Checking ..."):
            st.session_state["check"] = live_call("POST", "/setup/system-check", index=idx)
    show_check(st.session_state.get("check"))
    state = client_state(cfg())
    auto = st.checkbox("Start HBU Monitor automatically when I log in to Windows", value=bool(state.get("autostart")))
    if st.button("Finish and start monitoring", type="primary", key="finish"):
        target, workdir, args = launcher_target()
        ok = set_autostart(auto, target, workdir, args)
        save_client_state(cfg(), setup_done=True, autostart_asked=True, autostart=auto and ok)
        r = live_call("POST", "/setup/reload", start="true")
        if r:
            st.success("Monitoring started. Open the Live monitor tab.")


def stepper_html(step: int) -> str:
    items = []
    for i, label in enumerate(STEPS):
        state = "done" if i < step else ("now" if i == step else "next")
        icon = {"done": "✓", "now": "▶", "next": "○"}[state]
        kind = {"done": "ok", "now": "info", "next": "neutral"}[state]
        items.append(dash.chip(f"{icon} {label}", state, kind))
    return '<div class="hbu-chips" aria-label="Setup progress">' + "".join(items) + "</div>"


def tab_setup() -> None:
    st.caption("Settings stay on this PC. You can rerun any step later.")
    step = st.session_state.setdefault("step", 0)
    st.markdown(stepper_html(step), unsafe_allow_html=True)
    step = st.radio("Step", range(len(STEPS)), index=step, format_func=lambda i: STEPS[i], horizontal=True)
    st.session_state["step"] = step
    [step_camera, step_speakers, step_person, step_finish][step]()


# ---------------------------------------------------------------------- system check, help
def show_check(r: dict | None) -> None:
    if not r:
        return
    for w in r.get("warnings", []):
        st.warning(w)
    cam = r.get("camera") or {}
    if cam.get("recommended"):
        rec = cam["recommended"]
        saved = " (saved)" if r.get("applied") else ""
        st.info(
            f"Camera {cam.get('resolution')}: pose model {rec['measured_fps']} fps -> input {rec['pose_imgsz']} px, "
            f"processing up to {rec['max_process_fps']} frames/s{saved}"
        )
    if not r.get("warnings"):
        st.success("No problems found.")


def tab_check() -> None:
    st.caption("Run while nobody needs monitoring: the camera test pauses the monitor for about 30 s.")
    if st.button("Run system check now", key="check_now"):
        with st.spinner("Checking ..."):
            idx = safety_config(cfg()).live.camera_index
            st.session_state["check"] = live_call("POST", "/setup/system-check", index=idx)
    show_check(st.session_state.get("check") or live_call("GET", "/setup/system-check"))


HELP_INTRO = """
### How to cancel an alarm
- Press **I AM OK** (the big red button), or
- raise **both arms above your head for about 2 seconds** (works lying on the floor too), or
- press **Space** on the dashboard (or **c** / **Space** in the monitor page).

Standing up steadily for 3 seconds also ends a check-in. The fall alarm always has priority over the
task assistant: during a check-in or an alarm the task assistant pauses and stays silent.

### The three task routines
"""


def tab_help() -> None:
    from hbu.assist.task_guidance import list_routines

    st.markdown(HELP_INTRO)
    for rid, r in list_routines(cfg().path(cfg().assist.tasks_dir)).items():
        steps = " → ".join(f"{s.title}{' (optional)' if s.optional else ''}" for s in r.steps)
        st.markdown(f"- **{r.title}** (`{rid}`): {steps}")
    st.caption("The task assistant needs your hands and the objects visible and good light. A kettle or a pill "
               "bottle is not a standard detector object; see LIMITATIONS.")  # fmt: skip
    docs = PROJECT_ROOT / "docs" / "client"
    names = sorted(p.stem for p in docs.glob("*.md")) if docs.is_dir() else []
    if not names:
        st.info("The client guides are in the docs folder of the installation.")
        return
    pick = st.selectbox("Guide", names, index=names.index("USER_GUIDE") if "USER_GUIDE" in names else 0)
    st.markdown((docs / f"{pick}.md").read_text(encoding="utf-8"))


def main() -> None:
    st.set_page_config(page_title="HBU Assistive Monitor", layout="wide", initial_sidebar_state="collapsed")
    st.html(dash.CSS)
    st.title("HBU Assistive Monitor")
    first = not client_state(cfg()).get("setup_done")
    # the open tab is kept in the URL (?main_tab=Live+monitor), so a link can open a given tab
    tabs = st.tabs(TABS, key="main_tab", default="Setup" if first else "Live monitor", bind="query-params")
    views = [tab_live, tab_tasks, tab_history, tab_upload_results, tab_setup, tab_check, tab_help]
    for tab, render in zip(tabs, views, strict=True):
        if tab.open:  # lazy: only the open tab runs (no hidden polling or camera preview)
            with tab:
                render()


if __name__ == "__main__":
    main()

"""Streamlit UI for the assistive pipeline (tea making is the default scenario).

Run: ``streamlit run src/hbu/app/ui.py``

Tabs: Upload Video, Live Webcam, Task Mode (Make Tea by default, checklist beside the
video), Settings, Results. The pipeline runs in-process by default; set an API URL in
Settings to use the FastAPI service instead.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hbu.app.service import analyze_video, ensure_samples, sample_task, settings_overrides  # noqa: E402
from hbu.assist.task_guidance import list_routines  # noqa: E402
from hbu.config import Config, load_config  # noqa: E402
from hbu.factory import build_pipeline  # noqa: E402
from hbu.synthetic import sample_names, split_sample  # noqa: E402
from hbu.viz import timeline_figure  # noqa: E402

STATUS_ICON = {
    "done": "✅",
    "done_late": "☑️ (late)",
    "current": "▶️",
    "upcoming": "⬜",
    "missed": "⚠️ missed",
    "skipped_optional": "➖ skipped (optional)",
}


@st.cache_resource
def base_config() -> Config:
    return load_config()


def current_config() -> Config:
    s = st.session_state
    return base_config().updated(
        settings_overrides(
            task=s.get("task", "make_tea"),
            prompt_mode=s.get("prompt_mode", "adaptive"),
            backends=s.get("backends"),
            verbosity=s.get("verbosity", "normal"),
            audio=s.get("audio", True),
            quiet=s.get("quiet", False),
            stride=s.get("stride", 1),
        )
    )


# ---------------------------------------------------------------------- analysis runners
def run_local(source: Path) -> None:
    cfg = current_config()
    bar = st.progress(0.0, text="Analysing...")
    status = st.empty()

    def progress(n: int, total: int, ctx: Any) -> None:
        frac = min(1.0, n / total) if total and total > 0 else 0.0
        act = ctx.activity.activity_label.replace("_", " ") if ctx.activity else "-"
        bar.progress(frac, text=f"Frame {n}/{max(total, n)} - {act}")
        if ctx.feedback:
            status.info(ctx.feedback[-1].text)

    run_dir = Path(tempfile.mkdtemp(prefix="hbu_ui_"))
    result, data = analyze_video(cfg, source, run_dir, progress, cfg.app.max_processing_s)
    bar.progress(1.0, text=f"Done: {result.frames} frames at {result.timing['fps']} FPS")
    st.session_state["result"] = {"data": data, "video": str(result.video_path or ""), "run_dir": str(run_dir)}


def run_remote(source: Path, api_url: str, sample: str | None = None) -> None:
    """Run the analysis on the FastAPI service and copy its outputs into a local run folder.

    Bundled synthetic samples go through ``/analyze/sample`` so the server uses their
    ground-truth sidecar (an uploaded copy would lose it and get real perception).
    """
    import httpx

    task = st.session_state.get("task", "make_tea")
    bar = st.progress(0.0, text="Uploading...")
    with httpx.Client(base_url=api_url, timeout=60) as client:
        if sample:
            scenario, variant = split_sample(sample)
            r = client.post("/analyze/sample", params={"scenario": scenario, "variant": variant, "task": task})
        else:
            with open(source, "rb") as fh:
                r = client.post("/analyze/video", files={"file": (source.name, fh, "video/mp4")}, data={"task": task})
        r.raise_for_status()
        job = r.json()["job_id"]
        while True:
            s = client.get(f"/jobs/{job}").json()
            bar.progress(float(s["progress"]), text=f"{s['status']} ({s['frames']} frames)")
            if s["status"] in ("done", "failed"):
                break
            time.sleep(1.0)
        if s["status"] == "failed":
            st.error(s["error"])
            return
        data = client.get(f"/jobs/{job}/result").json()
        run_dir = Path(tempfile.mkdtemp(prefix="hbu_remote_"))
        out = run_dir / "annotated.mp4"
        out.write_bytes(client.get(f"/jobs/{job}/video").content)
        log = client.get(f"/jobs/{job}/vlm_log")
        if log.status_code == 200:
            (run_dir / base_config().vlm.log_file).write_bytes(log.content)
        for f in data.get("feedback", []):
            if f.get("audio_path"):
                name = Path(f["audio_path"]).name
                audio = client.get(f"/jobs/{job}/audio/{name}")
                if audio.status_code == 200:
                    (run_dir / "audio").mkdir(exist_ok=True)
                    (run_dir / "audio" / name).write_bytes(audio.content)
    st.session_state["result"] = {"data": data, "video": str(out), "run_dir": str(run_dir)}


def analyse(source: Path, sample: str | None = None) -> None:
    api = st.session_state.get("api_url", "").strip()
    try:
        # a statement, not a conditional expression: Streamlit "magic" would render its None result
        if api:
            run_remote(source, api, sample)
        else:
            run_local(source)
    except Exception as exc:  # show any failure in the UI
        st.error(f"Analysis failed: {type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------- shared views
def checklist_at(task: dict[str, Any], frame: int | None) -> list[tuple[str, str]]:
    """Checklist rows at a given frame (None = final state), rebuilt from completion records."""
    steps = task["steps"]
    if frame is None:
        return [(s["title"] + (" (optional)" if s["optional"] else ""), s["status"]) for s in steps]
    done_at = {c["step"]: c["frame"] for c in task.get("completions", [])}
    order = [s["step_id"] for s in steps]
    done = {sid for sid, f in done_at.items() if f <= frame}
    last_done = max((order.index(s) for s in done), default=-1)
    rows, current_set = [], False
    for i, s in enumerate(steps):
        sid = s["step_id"]
        if sid in done:
            status = "done"
        elif i < last_done:
            status = "skipped_optional" if s["optional"] else "missed"
        elif not current_set:
            status, current_set = "current", True
        else:
            status = "upcoming"
        rows.append((s["title"] + (" (optional)" if s["optional"] else ""), status))
    return rows


def show_checklist(task: dict[str, Any] | None, frame: int | None = None) -> None:
    if not task:
        st.caption("No task routine was active for this run.")
        return
    st.markdown(f"**{task['title']}**")
    for title, status in checklist_at(task, frame):
        st.markdown(f"{STATUS_ICON.get(status, '⬜')} {title}")
    issues = [i for i in task.get("issues", []) if frame is None or i["frame"] <= frame]
    for i in issues:
        st.warning(i["message"])
    if task.get("finished") and (
        frame is None or frame >= max((c["frame"] for c in task.get("completions", [])), default=0)
    ):
        st.success("Routine complete")


def feedback_table(data: dict[str, Any]) -> pd.DataFrame:
    rows = [
        {
            "time (s)": f["timestamp"],
            "priority": f["category"],
            "message": f["text"],
            "audio": Path(f["audio_path"]).name if f.get("audio_path") else "",
        }
        for f in data.get("feedback", [])
    ]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- tabs
def tab_upload() -> None:
    st.subheader("Analyse a video")
    st.write(
        "Upload a short clip of someone making tea or taking medicine (the routine chosen in Task Mode "
        "is followed), or use a bundled synthetic session (simulated scene + simulated perception, so it "
        "runs without any model downloads)."
    )
    c1, c2 = st.columns(2)
    with c1:
        up = st.file_uploader("Video file", type=[e.strip(".") for e in base_config().app.allowed_extensions])
        if up is not None and st.button("Analyse uploaded video", type="primary"):
            tmp = Path(tempfile.mkdtemp(prefix="hbu_up_")) / up.name
            tmp.write_bytes(up.getbuffer())
            analyse(tmp)
    with c2:
        sample = st.selectbox(
            "Synthetic session",
            sample_names(),
            index=0,
            format_func=lambda n: n.replace("_", " ", 1).replace("_", " "),
            help="tea: normal / skip step (no stirring) / out of order (tea before water) / no sugar "
            "(optional step left out) / rushed (kettle moved fast). medicine: normal / forgot pill / "
            "double dose (a second pill is taken).",
        )
        if st.button("Analyse synthetic sample"):
            # a sample follows its own routine (Task Mode switches to it)
            st.session_state["task"] = sample_task(sample)
            analyse(ensure_samples(base_config(), (sample,))[sample], sample)
    if "result" in st.session_state:
        st.success("Analysis ready - see the Task Mode and Results tabs.")


def tab_task() -> None:
    st.subheader("Task Mode")
    routines = list_routines(base_config().path(base_config().assist.tasks_dir))
    ids = list(routines)
    default = ids.index("make_tea") if "make_tea" in ids else 0
    choice = st.selectbox(
        "Routine",
        ids,
        index=ids.index(st.session_state.get("task", ids[default])),
        format_func=lambda i: routines[i].title,
    )
    st.session_state["task"] = choice
    res = st.session_state.get("result")
    if not res:
        st.info(
            "Run an analysis (Upload Video tab) to see the routine progress here. "
            f"Selected routine: {routines[choice].title}."
        )
        return
    data = res["data"]
    col_v, col_c = st.columns([3, 2])
    with col_v:
        if res["video"] and Path(res["video"]).is_file():
            st.video(res["video"])
        n = int(data["meta"]["frames"])
        fps = float(data["meta"]["fps_processed"]) or 15.0
        t = st.slider("Show checklist at time (s)", 0.0, max(0.1, n / fps), n / fps, 0.5)
    with col_c:
        show_checklist(data.get("task"), int(t * fps) if t < n / fps else None)
        fb = [f for f in data.get("feedback", []) if f["timestamp"] <= t]
        if fb:
            st.markdown("**Guidance so far**")
            for f in fb[-6:]:
                st.write(f"`{f['timestamp']:5.1f}s` {f['text']}")


def tab_webcam() -> None:
    st.subheader("Live webcam (snapshot mode)")
    st.write(
        "Each snapshot is processed by the same pipeline with real perception (YOLOv8n + MediaPipe; "
        "weights download on first use). For continuous streaming use the API's `WS /stream`."
    )
    shot = st.camera_input("Take a snapshot")
    if shot is None:
        return
    if "live_pipe" not in st.session_state:
        cfg = current_config().updated({"perception": {"mode": "real"}, "assist": {"modalities": {"audio": False}}})
        pipe = build_pipeline(cfg)
        pipe.start(None, None)
        st.session_state["live_pipe"] = pipe
        st.session_state["live_idx"] = 0
        st.session_state["live_t0"] = time.monotonic()
    pipe = st.session_state["live_pipe"]
    frame = cv2.imdecode(np.frombuffer(shot.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    try:
        ctx = pipe.process_frame(frame, st.session_state["live_idx"], time.monotonic() - st.session_state["live_t0"])
    except Exception as exc:
        st.error(f"Live perception unavailable: {exc}")
        return
    st.session_state["live_idx"] += 1
    st.image(cv2.cvtColor(pipe.annotate(frame, ctx), cv2.COLOR_BGR2RGB), width="stretch")
    if ctx.feedback:
        st.info(" ".join(f.text for f in ctx.feedback))
    st.json(ctx.to_dict(compact=True))


LIVE_COLOUR = {"ALARM": "#d22", "PRE_ALARM": "#d22", "PERSON_LOST": "#d22", "CHECK_IN": "#e80"}
LIVE_COLOUR.update(CONFIRMED_DOWN="#e80", POSSIBLE_FALL="#e80")


def live_api() -> str:
    default = f"http://127.0.0.1:{os.environ.get('HBU_API_PORT') or 8000}"  # set by the launcher
    return (st.session_state.get("api_url") or default).rstrip("/")


def live_call(method: str, path: str, **params: Any) -> dict[str, Any] | None:
    import requests

    try:
        r = requests.request(method, f"{live_api()}{path}", params=params or None, timeout=30)
    except requests.RequestException:
        st.warning(f"The API at {live_api()} is not reachable. Start it with run_local.bat or run_live.bat.")
        return None
    if r.status_code >= 400:
        st.error(
            r.json().get("detail", r.text)
            if r.headers.get("content-type", "").startswith("application/json")
            else r.text
        )
        return None
    return r.json()


def tab_live_monitor() -> None:
    st.subheader("Live Monitor: falls")
    st.caption(
        "Assistive aid, not a medical device: it can miss falls or raise false alarms, needs the whole body "
        "in view, and needs the consent of anyone filmed. No video is recorded; one snapshot is kept at an alarm."
    )
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    source = c1.text_input("Source: webcam index, video file path, or synthetic:fall_still", value="0")
    scale = c2.number_input("Clock x (video files only)", 1.0, 100.0, 1.0, help="Test only: accelerates the clock")
    if c3.button("Start", width="stretch"):
        live_call("POST", "/live/start", source=source, time_scale=scale)
    if c4.button("Stop", width="stretch"):
        live_call("POST", "/live/stop")
    left, right = st.columns([3, 2])
    with left:
        st.iframe(f"{live_api()}/live/page", height=560)
    with right:
        live_panel()


@st.fragment(run_every=1.0)
def live_panel() -> None:
    s = live_call("GET", "/live/status")
    if s is None:
        return
    colour = LIVE_COLOUR.get(s["state"], "#2a2")
    clock = f" (TEST CLOCK x{s['time_scale']:g})" if s.get("accelerated") else ""
    st.markdown(
        f"<div style='font-size:2.6em;font-weight:700;color:{colour}'>{s['state'].replace('_', ' ')}{clock}</div>",
        unsafe_allow_html=True,
    )
    if s.get("countdown_s") is not None:
        st.markdown(
            f"<div style='font-size:1.8em'>{s['next_step']} in {s['countdown_s']:.0f} s</div>", unsafe_allow_html=True
        )
    if s["banner"]["text"]:
        (st.error if s["banner"]["level"] == "alarm" else st.warning)(s["banner"]["text"])
    for w in s.get("warnings", []):
        st.warning(w)
    if st.button("I am OK", type="primary", width="stretch", key="live_ok"):
        live_call("POST", "/live/cancel", source="UI button")
    if st.button("Test alarm", width="stretch", key="live_test"):
        live_call("POST", "/live/test-alarm")
    st.caption(
        f"{s.get('source') or 'not running'} | camera: {s.get('camera')} | {s['fps']['processed']} fps processed, "
        f"{s['fps']['dropped']} frames dropped"
    )
    people = s.get("persons", [])
    if people:
        st.dataframe(
            pd.DataFrame(
                [
                    {"person": p["person_id"], "body action": p.get("action") or "-", "fall state": p["state"]}
                    for p in people
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    events = s.get("events", [])
    if events:
        st.dataframe(
            pd.DataFrame(
                [
                    {"time": e["time"], "kind": e["kind"], "event": e.get("state", ""), "detail": e["text"]}
                    for e in events[::-1]
                ]
            ),
            width="stretch",
            height=260,
        )


def tab_settings() -> None:
    st.subheader("Settings")
    s = st.session_state
    cfg = base_config()
    s["backends"] = st.multiselect(
        "VLM backend chain (tried in order)",
        ["anthropic", "local_hf", "mock"],
        default=s.get("backends", cfg.vlm.backends),
        help="anthropic needs ANTHROPIC_API_KEY; local_hf downloads SmolVLM; mock is offline and never changes results",
    )
    s["prompt_mode"] = st.radio(
        "Prompting",
        ["adaptive", "static"],
        horizontal=True,
        index=["adaptive", "static"].index(s.get("prompt_mode", "adaptive")),
    )
    s["verbosity"] = st.radio(
        "Verbosity",
        ["brief", "normal", "detailed"],
        horizontal=True,
        index=["brief", "normal", "detailed"].index(s.get("verbosity", "normal")),
    )
    s["audio"] = st.toggle("Spoken feedback (audio files)", value=s.get("audio", True))
    s["quiet"] = st.toggle("Quiet mode (safety alerts only)", value=s.get("quiet", False))
    s["stride"] = st.slider("Detector stride (run detection every N frames)", 1, 5, s.get("stride", 1))
    s["api_url"] = st.text_input("FastAPI URL (empty = run in-process)", value=s.get("api_url", ""))


def tab_results() -> None:
    st.subheader("Results")
    res = st.session_state.get("result")
    if not res:
        st.info("No analysis yet.")
        return
    data = res["data"]
    meta = data["meta"]
    fps = float(meta["fps_processed"]) or 15.0
    if meta.get("synthetic_perception"):
        st.caption("Perception for this run was simulated from the synthetic scene's ground truth.")
    t = data.get("timing", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Frames", meta["frames"])
    c2.metric("Processing FPS", t.get("fps", 0))
    c3.metric("VLM calls", data.get("vlm", {}).get("calls", 0))
    c4.metric("Feedback messages", data.get("feedback_stats", {}).get("emitted", 0))
    st.markdown("**Activity timeline**")
    st.pyplot(timeline_figure({"recognised": data.get("activity_events", [])}, fps, "Recognised activities"))
    st.markdown("**Activities**")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "activity": e["activity_label"],
                    "start (s)": round(e["start_frame"] / fps, 1),
                    "end (s)": round(e["end_frame"] / fps, 1),
                    "confidence": e["confidence"],
                    "evidence": "; ".join(e["evidence"]),
                }
                for e in data.get("activity_events", [])
            ]
        ),
        width="stretch",
    )
    st.markdown("**Interaction events**")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "time (s)": e.get("timestamp"),
                    "event": e["kind"],
                    "hand": e["interaction"]["hand_side"],
                    "relation": e["interaction"]["relation"],
                    "object": e["interaction"]["object_label"],
                }
                for e in data.get("interaction_events", [])
            ]
        ),
        width="stretch",
    )
    st.markdown("**Feedback log**")
    st.dataframe(feedback_table(data), width="stretch")
    audio_dir = Path(res["run_dir"]) / "audio"
    files = sorted(audio_dir.glob("*")) if audio_dir.is_dir() else []
    if files:
        pick = st.selectbox("Play spoken feedback", [f.name for f in files])
        st.audio(str(audio_dir / pick))
    st.markdown("**VLM prompts and responses**")
    vlm_log = Path(res["run_dir"]) / base_config().vlm.log_file
    rows = [json.loads(line) for line in vlm_log.read_text(encoding="utf-8").splitlines()] if vlm_log.is_file() else []
    if rows:
        i = st.selectbox(
            "VLM call",
            range(len(rows)),
            format_func=lambda k: f"{rows[k]['timestamp']:.1f}s {rows[k]['template']} ({rows[k]['backend']})",
        )
        st.code(rows[i]["prompt"], language="text")
        st.code(rows[i]["raw_response"], language="json")
    else:
        st.caption("No VLM calls logged for this run.")
    c1, c2 = st.columns(2)
    c1.download_button("Download log.json", json.dumps(data, indent=1), "log.json", "application/json")
    if res["video"] and Path(res["video"]).is_file():
        c2.download_button("Download annotated video", Path(res["video"]).read_bytes(), "annotated.mp4", "video/mp4")


def main() -> None:
    st.set_page_config(page_title="HBU Assistive - Tea Assistant", layout="wide")
    st.title("Human Behaviour Understanding - Tea-Making Assistant")
    st.caption(
        "Detects hands and objects, recognises what you are doing, and guides you step by step "
        "through making tea or taking your medicine."
    )
    tabs = st.tabs(["Upload Video", "Live Webcam", "Task Mode", "Settings", "Results", "Live Monitor"])
    with tabs[0]:
        tab_upload()
    with tabs[1]:
        tab_webcam()
    with tabs[2]:
        tab_task()
    with tabs[3]:
        tab_settings()
    with tabs[4]:
        tab_results()
    with tabs[5]:
        tab_live_monitor()


if __name__ == "__main__":  # streamlit runs this file as __main__; client_ui.py imports it
    main()

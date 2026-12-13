"""Presentation of the live dashboard (pure functions, no Streamlit): the status hero card, chips,
the task checklist, the health strip and the event log, from ``/live/status``.

Accessibility: every colour comes with an icon and a text label (no colour-only meaning);
colours meet WCAG AA contrast (4.5:1 or better) on their backgrounds; pulsing stops when the
user prefers reduced motion.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from typing import Any

# kind -> (text colour, background colour); all pairs >= 4.5:1
PALETTE = {
    "ok": ("#14532d", "#dcfce7"),
    "info": ("#0c3c78", "#dbeafe"),
    "warn": ("#713f12", "#fef3c7"),
    "alarm": ("#ffffff", "#b91c1c"),
    "off": ("#1f2937", "#e5e7eb"),
    "neutral": ("#1f2937", "#f3f4f6"),
}


@dataclass
class View:
    kind: str  # ok | info | warn | alarm | off
    icon: str
    title: str
    text: str
    countdown: str = ""


STATE_VIEW = {
    "MONITORING": ("ok", "✅", "MONITORING", "Everything looks normal"),
    "RECOVERED": ("ok", "✅", "MONITORING", "Up again: everything looks normal"),
    "CANCELLED_BY_USER": ("ok", "✅", "MONITORING", "Cancelled: you said you are OK"),
    "POSSIBLE_FALL": ("warn", "⚠️", "POSSIBLE FALL", "A possible fall was seen: checking"),
    "CONFIRMED_DOWN": ("warn", "⚠️", "POSSIBLE FALL", "Still on the floor"),
    "CHECK_IN": ("info", "💬", "CHECK-IN", "Are you OK? Press I AM OK or raise both arms for 2 seconds"),
    "PRE_ALARM": ("warn", "⚠️", "PRE-ALARM", "Help will be called unless you press I AM OK"),
    "PERSON_LOST": ("warn", "⚠️", "PERSON NOT VISIBLE", "Not visible after a fall: the countdown continues"),
    "ALARM": ("alarm", "🚨", "ALARM", "Alarm sounding. Get help now, or press I AM OK if you are fine"),
}
EPISODE = {"POSSIBLE_FALL", "CONFIRMED_DOWN", "CHECK_IN", "PRE_ALARM", "PERSON_LOST", "ALARM"}
NEXT = {"check-in": "check-in", "pre-alarm": "warning", "alarm": "alarm"}


def view(status: dict[str, Any] | None) -> View:
    """What the hero card shows. A fall episode always wins over camera or pause states."""
    if not status:
        return View("off", "🔌", "NO CONNECTION", "The monitor service is not reachable: start HBU again")
    state = status.get("state", "MONITORING")
    if state in EPISODE:
        kind, icon, title, text = STATE_VIEW[state]
        cd = status.get("countdown_s")
        countdown = (
            f"{NEXT.get(status.get('next_step'), status.get('next_step'))} in {cd:.0f} s" if cd is not None else ""
        )
        if status.get("test"):
            text = "TEST ALARM (no one has fallen)"
        return View(kind, icon, title, text, countdown)
    if status.get("test"):
        return View("alarm", "🔔", "TEST ALARM", "Siren test: no one has fallen")
    if not status.get("running"):
        if status.get("wanted"):
            return View("off", "📷", "NO CAMERA", "Waiting for the camera to start")
        return View("off", "⏸️", "PAUSED", "Monitoring is paused: press Resume monitoring")
    if status.get("camera") in ("reconnecting", "stopped") or any("camera" in w for w in status.get("warnings", [])):
        return View("off", "📷", "NO CAMERA", "No picture from the camera: check that it is plugged in and uncovered")
    kind, icon, title, text = STATE_VIEW.get(state, STATE_VIEW["MONITORING"])
    return View(kind, icon, title, text)


def esc(text: Any) -> str:
    return html.escape(str(text))


def hero_html(v: View) -> str:
    fg, bg = PALETTE[v.kind]
    pulse = " hbu-pulse" if v.kind == "alarm" else ""
    cd = f'<div class="hbu-countdown">Next: {esc(v.countdown)}</div>' if v.countdown else ""
    return (
        f'<div class="hbu-hero{pulse}" role="status" aria-live="assertive" style="color:{fg};background:{bg}">'
        f'<div class="hbu-hero-title"><span aria-hidden="true">{v.icon}</span> {esc(v.title)}</div>'
        f'<div class="hbu-hero-text">{esc(v.text)}</div>{cd}</div>'
    )


def chip(label: str, value: str, kind: str = "neutral", icon: str = "") -> str:
    fg, bg = PALETTE[kind]
    ic = f'<span aria-hidden="true">{icon}</span> ' if icon else ""
    return f'<span class="hbu-chip" style="color:{fg};background:{bg}">{ic}<b>{esc(label)}:</b> {esc(value)}</span>'


def chips_html(status: dict[str, Any] | None) -> str:
    """Body action, hand-object action, fall state, and possible-injury indicators (only when present)."""
    if not status:
        return ""
    person = (status.get("persons") or [{}])[0]
    task = status.get("task") or {}
    state = status.get("state", "MONITORING")
    kind = STATE_VIEW.get(state, STATE_VIEW["MONITORING"])[0]
    out = [
        chip("Body", (person.get("action") or "-").replace("_", " "), "neutral", "🧍"),
        *(
            [chip("Activity", person["activity"].replace("_", " "), "info", "💻")]
            if person.get("activity") and person.get("activity") != person.get("action")
            else []
        ),
        chip("Hands", task.get("hand_object") or ("-" if task.get("running") else "no task running"), "info", "✋"),
        chip("Fall state", state.replace("_", " "), kind, STATE_VIEW.get(state, STATE_VIEW["MONITORING"])[1]),
    ]
    for p in status.get("persons", []):
        for ind in p.get("indicators", []):
            out.append(chip("Possible injury sign", ind, "warn", "🩹"))
    return '<div class="hbu-chips">' + "".join(out) + "</div>"


STEP_ICON = {
    "done": ("✓", "hbu-done", "done"),
    "done_late": ("✓", "hbu-done", "done late"),
    "current": ("▶", "hbu-current", "now"),
    "upcoming": ("○", "hbu-upcoming", "next"),
    "missed": ("!", "hbu-missed", "skipped"),
    "skipped_optional": ("–", "hbu-upcoming", "left out (optional)"),
}


def behaviour_html(b: dict[str, Any] | None) -> str:
    """Behaviour card: current stretches (sitting, computer, phone, not moving), today's totals,
    the latest smart prompt and any note (inactivity, less active than usual)."""
    if not b or not b.get("enabled"):
        return ""
    rows = [("Sitting", b.get("sitting_min", 0)), ("At the computer", b.get("working_min", 0)),
            ("On the phone", b.get("phone_min", 0)), ("Not moving", b.get("still_min", 0))]  # fmt: skip
    cells = "".join(
        f'<div class="hbu-stat"><span>{esc(label)}</span><b>{float(m):.0f} min</b></div>' for label, m in rows
    )
    today = b.get("today") or {}
    out = [f'<div class="hbu-stats" role="group" aria-label="Current stretches">{cells}</div>']
    out.append(
        f'<p class="hbu-muted">Today: active {today.get("active_min", 0):.0f} of '
        f"{today.get('monitored_min', 0):.0f} monitored minutes"
        + (" · quiet hours (no reminders)" if b.get("quiet_hours") else "")
        + "</p>"
    )
    prompts = b.get("prompts") or []
    if prompts:
        p = prompts[-1]
        out.append(f'<p class="hbu-prompt" aria-live="polite">💬 {esc(p.get("time", ""))} {esc(p["text"])}</p>')
    for n in (b.get("notes") or [])[-2:]:
        out.append(f'<p class="hbu-note">⚠️ {esc(n.get("time", ""))} {esc(n["text"])}</p>')
    return "".join(out)


HISTORY_GROUPS = {  # chart group -> activity labels (fixed order = fixed colour)
    "Active (walking, standing)": ("walking", "standing", "bending", "waving"),
    "Sitting": ("sitting",),
    "At the computer": ("working_at_computer",),
    "On the phone": ("using_phone",),
    "Reading": ("reading",),
    "Lying down": ("lying_down", "falling"),
}
# validated categorical palette (dataviz validator: lightness, chroma, CVD and normal-vision
# separation pass; contrast below 3:1 for some hues, so the chart is always shown with a table)
HISTORY_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]


def history_rows(days: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per day: minutes per activity group, monitored and active minutes, prompts, notes."""
    rows = []
    for d in days:
        secs = d.get("seconds", {})
        row: dict[str, Any] = {"Day": d["date"]}
        for group, labels in HISTORY_GROUPS.items():
            row[group] = round(sum(secs.get(lbl, 0.0) for lbl in labels) / 60, 1)
        seen = sum(d.get("seen_by_hour", [])) / 60
        row["Monitored (min)"] = round(seen, 1)
        row["Active share"] = f"{100 * sum(d.get('active_by_hour', [])) / 60 / seen:.0f}%" if seen else "-"
        events = d.get("events", [])
        row["Reminders"] = sum(e.get("kind") == "prompt" for e in events)
        row["Notes"] = sum(e.get("kind") in ("inactivity_concern", "less_active") for e in events)
        rows.append(row)
    return rows


def checklist_html(task: dict[str, Any] | None) -> str:
    """The live checklist: done (green check), current (bold, play icon), upcoming (muted), optional marked."""
    if not task:
        return ""
    rows = []
    for s in task.get("steps", []):
        icon, cls, word = STEP_ICON.get(s["status"], STEP_ICON["upcoming"])
        opt = ' <span class="hbu-opt">(optional)</span>' if s.get("optional") else ""
        rows.append(
            f'<li class="{cls}"><span class="hbu-step-icon" aria-hidden="true">{icon}</span> '
            f'{esc(s["title"])}{opt} <span class="hbu-sr">({word})</span></li>'
        )
    done = ' <span class="hbu-complete">✓ Routine complete</span>' if task.get("finished") else ""
    title = f'<div class="hbu-task-title">{esc(task.get("title", ""))}{done}</div>'
    return title + f'<ul class="hbu-checklist">{"".join(rows)}</ul>'


ISSUE_TEXT = {
    "missed": "skipped",
    "out_of_order": "out of order",
    "done_late": "done late",
    "repeated": "repeated",
}


def issue_lines(issues: list[dict[str, Any]]) -> list[str]:
    return [
        f"{ISSUE_TEXT.get(i.get('type', ''), i.get('type', ''))}: {i.get('message', i.get('step', ''))}" for i in issues
    ]


EVENT_ICON = {
    "state": "🔔",
    "alert": "📧",
    "cancel": "✋",
    "warning": "⚠️",
    "test": "🧪",
    "task": "📝",
    "info": "ℹ️",
    "start": "▶️",
}
EVENT_KIND = {"alert": "alarm", "warning": "warn", "cancel": "ok", "state": "info", "task": "neutral"}


def event_rows(events: list[dict[str, Any]], n: int | None = 8) -> list[dict[str, str]]:
    """Newest first: icon, time, short text, colour kind (with a text label)."""
    rows = []
    for e in reversed(events):
        kind = EVENT_KIND.get(e.get("kind", ""), "neutral")
        if e.get("state") == "ALARM":
            kind = "alarm"
        text = e.get("text", "")
        if e.get("state"):
            text = f"{e['state'].replace('_', ' ')}: {text}"
        rows.append({"icon": EVENT_ICON.get(e.get("kind", ""), "•"), "time": e.get("time", ""), "text": text,
                     "kind": kind, "label": e.get("kind", "")})  # fmt: skip
    return rows if n is None else rows[:n]


def events_html(rows: list[dict[str, str]]) -> str:
    items = []
    for r in rows:
        fg, bg = PALETTE[r["kind"]]
        items.append(
            f'<li style="color:{fg};background:{bg}"><span aria-hidden="true">{r["icon"]}</span> '
            f'<span class="hbu-ev-time">{esc(r["time"])}</span> <span class="hbu-ev-kind">{esc(r["label"])}</span> '
            f"{esc(r['text'])}</li>"
        )
    return f'<ul class="hbu-events">{"".join(items)}</ul>'


def health(status: dict[str, Any] | None) -> list[tuple[str, str, str, str]]:
    """(label, value, kind, icon) chips: camera, frame rate."""
    if not status:
        return [("Service", "not reachable", "off", "🔌")]
    cam = status.get("camera", "stopped")
    cam_view = {"ok": ("ok", "✅"), "reconnecting": ("warn", "⚠️")}.get(cam, ("off", "📷"))
    fps = (status.get("fps") or {}).get("processed", 0.0)
    out = [
        ("Camera", cam, cam_view[0], cam_view[1]),
        ("Speed", f"{fps:g} fps", "ok" if fps >= 4 else "warn", "⏱️"),
    ]
    return out


CSS = """
<style>
/* system font for text only: icon spans keep their own (offline) icon font */
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp button p, .stApp input,
.stApp textarea, .stApp [data-testid="stMarkdownContainer"] {
  font-family: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; }
html { font-size: 17px; }
.stApp { background: #ffffff; color: #111827; }
[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer, .stDeployButton,
[data-testid="stAppDeployButton"] { display: none !important; }
.stButton button { min-height: 48px; font-size: 1rem; border-radius: 10px; }
.st-key-iamok button, .st-key-iamok_big button { min-height: 64px; font-size: 1.35rem; font-weight: 700;
  background: #b91c1c !important; color: #ffffff !important; border: 2px solid #7f1d1d !important; }
.st-key-iamok_big button { min-height: 96px; }
.st-key-iamok button p { font-size: 1.25rem; font-weight: 800; white-space: nowrap; }
.st-key-iamok_big button p { font-size: 2.4rem; font-weight: 900; letter-spacing: .04em; }
.hbu-card { border-radius: 16px; border: 1px solid #d1d5db; padding: 8px; background: #f9fafb; }
.hbu-card img { width: 100%; border-radius: 12px; display: block; }
.hbu-caption { margin-top: 8px; padding: 10px 14px; border-radius: 12px; background: #dbeafe; color: #0c3c78;
  font-size: 1.15rem; font-weight: 600; }
.hbu-hero { border-radius: 18px; padding: 18px 20px; margin-bottom: 10px; }
.hbu-hero-title { font-size: 2.1rem; font-weight: 800; letter-spacing: .02em; }
.hbu-hero-text { font-size: 1.15rem; margin-top: 4px; }
.hbu-countdown { font-size: 1.6rem; font-weight: 700; margin-top: 8px; }
.hbu-pulse { animation: hbu-pulse 1.2s ease-in-out infinite; }
@keyframes hbu-pulse { 50% { box-shadow: 0 0 0 10px rgba(185, 28, 28, .35); } }
@media (prefers-reduced-motion: reduce) { .hbu-pulse { animation: none; } }
.hbu-chips { display: flex; flex-wrap: wrap; gap: 8px; margin: 6px 0 10px; }
.hbu-chip { display: inline-block; padding: 6px 12px; border-radius: 999px; font-size: .95rem; }
.hbu-stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin: 6px 0; }
.hbu-stat { background: #f1f5f9; color: #1e293b; border-radius: 10px; padding: 6px 8px; font-size: .9rem; }
.hbu-stat b { display: block; font-size: 1.15rem; }
.hbu-muted { color: #475569; font-size: .9rem; margin: 4px 0; }
.hbu-prompt { background: #dbeafe; color: #0c3c78; border-radius: 10px; padding: 8px 12px; margin: 6px 0; }
.hbu-note { background: #fef3c7; color: #713f12; border-radius: 10px; padding: 8px 12px; margin: 6px 0; }
.hbu-task-title { font-weight: 700; font-size: 1.1rem; margin-top: 4px; }
.hbu-complete { color: #14532d; background: #dcfce7; border-radius: 999px; padding: 2px 10px; margin-left: 8px; }
.hbu-checklist { list-style: none; padding-left: 0; margin: 6px 0; }
.hbu-checklist li { padding: 6px 4px; font-size: 1.05rem; }
.hbu-done { color: #14532d; } .hbu-done .hbu-step-icon { color: #15803d; font-weight: 800; }
.hbu-current { font-weight: 800; color: #0c3c78; } .hbu-upcoming { color: #4b5563; } .hbu-missed { color: #713f12; }
.hbu-opt { font-style: italic; color: #4b5563; }
.hbu-sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); }
.hbu-events { list-style: none; padding-left: 0; margin: 0; }
.hbu-events li { padding: 6px 10px; border-radius: 8px; margin-bottom: 4px; font-size: .95rem; }
.hbu-ev-time { font-variant-numeric: tabular-nums; font-weight: 600; }
.hbu-ev-kind { text-transform: uppercase; font-size: .75rem; letter-spacing: .05em; }
</style>
"""

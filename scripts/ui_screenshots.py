"""Screenshots of the client dashboard in its main states -> docs/figures/ui_*.png (offline).

    python scripts/ui_screenshots.py

A stub API (127.0.0.1:8199) serves fixed status data for each state and a SYNTHETIC stick-figure
camera image, and also serves the real React client (src/hbu/app/web, built from frontend/);
headless Microsoft Edge (or Chrome) captures the page. No camera, no network, nothing recorded.
"""

from __future__ import annotations

import copy
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.responses import HTMLResponse, Response, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from hbu.live.camera import SkeletonSource  # noqa: E402
from hbu.live.draw import draw_live  # noqa: E402

API_PORT = 8199
BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
]
STEPS = [("pour", "Pour hot water", False), ("add_tea", "Add tea", False), ("add_sugar", "Add sugar or milk", True),
         ("stir", "Stir", False), ("drink", "Drink or serve", False)]  # fmt: skip
EVENTS = [
    {"n": 1, "t": 0.0, "time": "10:02:11", "kind": "start", "text": "monitoring camera 0"},
    {"n": 2, "t": 1.0, "time": "10:02:40", "kind": "info", "text": "pose model ready"},
    {"n": 3, "t": 30.0, "time": "10:03:10", "kind": "task", "text": "routine started: Make tea"},
]


def task(done: int, finished: bool = False) -> dict:
    steps = []
    for i, (sid, title, opt) in enumerate(STEPS):
        status = "done" if i < done or finished else ("current" if i == done else "upcoming")
        steps.append({"step_id": sid, "title": title, "status": status, "optional": opt})
    nxt = None if finished else f"Next: {INSTRUCTIONS[done]}."
    return {"running": True, "routine": "make_tea", "title": "Make tea", "finished": finished,
            "task": {"task_id": "make_tea", "title": "Make tea", "steps": steps, "finished": finished, "issues": []},
            "next_instruction": nxt, "issues": [], "messages": [], "hand_object": "holding spoon",
            "paused": False, "fps": 3.1, "routines": ROUTINES}  # fmt: skip


INSTRUCTIONS = ["pour hot water", "add tea", "add sugar or milk", "stir the tea with the spoon", "drink"]
ROUTINES = {"make_tea": "Make tea", "brush_teeth": "Brush teeth", "take_medicine_reminder": "Take medicine"}
BASE = {
    "state": "MONITORING", "countdown_s": None, "next_step": None, "running": True, "wanted": True, "camera": "ok",
    "warnings": [], "test": False, "siren": False, "banner": {"text": "", "level": "none"}, "messages": [],
    "persons": [{"person_id": 0, "state": "MONITORING", "action": "standing", "indicators": []}],
    "fps": {"processed": 8.4, "process_ms": 115, "dropped": 0}, "alerts": {"sinks": []},
    "events": EVENTS, "task": {"running": False, "routine": None, "routines": ROUTINES}, "time_scale": 1.0,
    "hand_object": None,
    "behaviour": {"enabled": True, "activity": "standing", "sitting_min": 0.0, "working_min": 0.0, "phone_min": 0.0,
                  "still_min": 0.0, "today": {"active_min": 74, "monitored_min": 212}, "quiet_hours": False,
                  "prompts": [{"time": "09:46:10", "text": "You have been sitting for 45 minutes. Time to stand up "
                               "and stretch your legs."}], "notes": []},
}  # fmt: skip

# stub activity records for the History tab (illustrative values, not measurements)
HISTORY = [
    {"date": d, "seconds": {"walking": w * 60, "standing": st * 60, "sitting": si * 60, "working_at_computer": c * 60,
                            "using_phone": ph * 60, "lying_down": ly * 60},
     "active_by_hour": [0.0] * 8 + [(w + st) * 60 / 4] * 4 + [0.0] * 12,
     "seen_by_hour": [0.0] * 8 + [(w + st + si + c + ph + ly) * 60 / 4] * 4 + [0.0] * 12,
     "events": [{"time": "10:15:00", "kind": "prompt", "text": "You have been sitting for 45 minutes."}]}
    for d, w, st, si, c, ph, ly in (("2026-12-08", 30, 45, 80, 60, 20, 5), ("2026-12-09", 25, 40, 95, 50, 30, 10),
                                    ("2026-12-10", 35, 50, 70, 65, 15, 5), ("2026-12-11", 15, 30, 120, 40, 35, 20))
]  # fmt: skip
TABS = {"history": "history", "routines": "tasks", "setup": "setup"}  # state -> tab (default: live)


def states() -> dict[str, dict]:
    def s(**over):
        d = copy.deepcopy(BASE)
        d.update(over)
        return d

    alarm_events = EVENTS + [
        {"n": 4, "t": 60, "time": "10:04:01", "kind": "state", "state": "POSSIBLE_FALL",
         "text": "fast drop to the floor"},
        {"n": 5, "t": 70, "time": "10:04:11", "kind": "state", "state": "CHECK_IN", "text": "still down: check in"},
        {"n": 6, "t": 120, "time": "10:05:01", "kind": "state", "state": "ALARM", "text": "alarm"},
        {"n": 7, "t": 120, "time": "10:05:01", "kind": "alert", "text": "alarm alert raised"},
    ]  # fmt: skip
    down = [{"person_id": 0, "state": "CHECK_IN", "action": "lying_down", "indicators": []}]
    return {
        "monitoring": s(task=task(3), hand_object="holding spoon",
                        persons=[{"person_id": 0, "state": "MONITORING", "action": "standing", "indicators": []}]),
        "check_in": s(state="CHECK_IN", countdown_s=17.0, next_step="pre-alarm", persons=down, events=alarm_events[:5]),
        "alarm": s(state="ALARM", siren=True, events=alarm_events,
                   persons=[{"person_id": 0, "state": "ALARM", "action": "lying_down",
                             "indicators": ["no movement after the fall"]}]),
        "no_camera": s(running=False, wanted=True, camera="reconnecting",
                         fps={"processed": 0.0, "process_ms": None, "dropped": 0}),
        "routine_complete": s(task=task(5, finished=True)),
        "history": s(),
        "routines": s(task=task(3), hand_object="holding spoon"),
    }  # fmt: skip


CURRENT: dict = {"state": "monitoring"}
FRAMES: dict[str, bytes] = {}


def frame_for(name: str, status: dict) -> bytes:
    if name not in FRAMES:
        lying = status["state"] in ("CHECK_IN", "ALARM")
        src = SkeletonSource("fall_still" if lying else "walk", fps=10.0)
        src.open()
        frames = src.frames
        idx = len(frames) - 1 if lying else 10
        src._i = idx
        ok, img, meta = src.read()
        out = draw_live(img, meta["persons"], {**status, "persons": [{**status["persons"][0], "person_id": 1}]})
        FRAMES[name] = cv2.imencode(".jpg", out)[1].tobytes()
    return FRAMES[name]


def stub_app() -> FastAPI:
    app = FastAPI()
    page = (ROOT / "src" / "hbu" / "app" / "live_page.html").read_text(encoding="utf-8")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/live/status")
    def status():
        return states()[CURRENT["state"]]

    @app.get("/task/status")
    def task_status():
        return states()[CURRENT["state"]]["task"]

    @app.get("/behaviour/history")
    def history(days: int = 7):
        return {"saved": True, "days": HISTORY}

    @app.get("/task/routines")
    def routines():
        return {k: {"title": v, "steps": []} for k, v in ROUTINES.items()}

    @app.get("/setup/system-check")
    def check():
        return {"warnings": [], "time": None}

    @app.get("/live/page")
    def live_page():
        return HTMLResponse(page)

    @app.get("/live/stream")
    def stream():
        name = CURRENT["state"]
        jpg = frame_for(name, states()[name])

        def gen():
            for _ in range(200):
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                time.sleep(0.2)

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/live/siren.wav")
    def siren():
        return Response(b"", media_type="audio/wav")

    @app.get("/settings")
    def settings():
        return {"person_name": "Rose", "camera_name": "Living room", "camera_index": 0, "check_in_s": 10,
                "pre_alarm_s": 30, "alarm_s": 60, "setup_done": True, "autostart": True,
                "disclaimer": "Assistive aid, not a medical device: it can miss falls or raise false alarms, needs the "
                "whole body in view, and needs the consent of anyone filmed."}  # fmt: skip

    @app.get("/samples")
    def samples():
        return [{"name": "tea_normal", "scenario": "tea", "variant": "normal", "routine": "make_tea"}]

    @app.get("/guides")
    def guides():
        return ["USER_GUIDE"]

    from hbu.app.client_api import WEB_DIR

    app.mount("/app", StaticFiles(directory=WEB_DIR, html=True), name="app")
    return app


def wait(url: str, timeout: float = 90.0) -> None:
    end = time.time() + timeout
    while time.time() < end:
        try:
            urllib.request.urlopen(url, timeout=2)
            return
        except OSError:
            time.sleep(1)
    raise TimeoutError(url)


def capture_states(port: int, out_dir: Path, settle_s: float = 4.0) -> dict[str, bool]:
    """Chrome DevTools protocol: open the dashboard, let Streamlit render, screenshot each state."""
    import base64
    import json

    from websockets.sync.client import connect

    with urllib.request.urlopen(f"http://127.0.0.1:{port}/json") as r:
        target = next(t for t in json.loads(r.read()) if t.get("type") == "page")
    results: dict[str, bool] = {}
    with connect(target["webSocketDebuggerUrl"], max_size=50_000_000) as ws:
        msg_id = 0

        def call(method: str, **params):
            nonlocal msg_id
            msg_id += 1
            ws.send(json.dumps({"id": msg_id, "method": method, "params": params}))
            while True:
                reply = json.loads(ws.recv())
                if reply.get("id") == msg_id:
                    return reply.get("result", {})

        call("Emulation.setDeviceMetricsOverride", width=1500, height=1250, deviceScaleFactor=1, mobile=False)
        call("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": "light"}])
        first = True
        for name in states():
            CURRENT["state"] = name
            call("Page.navigate", url=f"http://localhost:{API_PORT}/app/?tab={TABS.get(name, 'live')}")
            time.sleep(settle_s * (2 if first else 1))  # Streamlit renders over a websocket after the page load
            first = False
            shot = call("Page.captureScreenshot", format="png", captureBeyondViewport=True)
            target_png = out_dir / f"ui_{name}.png"
            target_png.write_bytes(base64.b64decode(shot["data"]))
            results[name] = target_png.stat().st_size > 20_000
    return results


def main() -> int:
    browser = next((b for b in BROWSERS if Path(b).is_file()), None)
    if browser is None:
        print("No headless browser (Edge/Chrome) found: no screenshots taken.")
        return 1
    server = uvicorn.Server(uvicorn.Config(stub_app(), host="127.0.0.1", port=API_PORT, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    wait(f"http://127.0.0.1:{API_PORT}/health")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    out_dir = ROOT / "docs" / "figures"
    profile = ROOT / "build" / "edge_profile"
    port = 9333
    edge = subprocess.Popen(
        [browser, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={profile}",
         f"--remote-debugging-port={port}", "--force-color-profile=srgb", "about:blank"],
        creationflags=flags, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        wait(f"http://127.0.0.1:{port}/json/version", 60)
        shots = capture_states(port, out_dir)
        for name, ok in shots.items():
            print(f"ui_{name}.png: {'ok' if ok else 'FAILED'}")
    finally:
        edge.terminate()
        server.should_exit = True
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Client launcher and watchdog: starts the local API (127.0.0.1 only), which also serves the
React client, opens the browser at http://localhost:8000/app/, starts the fall monitor once
setup is done, and keeps everything running.

    pythonw -m hbu.app.launcher            # the "HBU Fall Monitor" shortcut
    python  -m hbu.app.launcher --stop     # "Stop HBU Monitor"

Watchdog: a service that exits or stops answering is restarted (backoff 2 s ... 60 s); the
monitor is restarted when it stopped without being asked to, or when the camera has been
reconnecting for over a minute. Logs: ``<install dir>/logs`` (or ``outputs/logs``).
Nothing here uses the internet: Ultralytics runs offline and the client is a local static build.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from hbu.config import PROJECT_ROOT

# Port 8000 unless HBU_API_PORT says otherwise (e.g. a test copy next to a running installation).
# The API serves the React client at /app/ (no separate UI server).
API_PORT = int(os.environ.get("HBU_API_PORT") or 8000)
HOST = "127.0.0.1"
API = f"http://{HOST}:{API_PORT}"
BROWSER_URL = f"http://localhost:{API_PORT}/app/"
CAMERA_GRACE_S = 60.0
log = logging.getLogger("hbu.launcher")


def logs_dir(root: Path = PROJECT_ROOT) -> Path:
    """<install dir>/logs when installed (app/ next to logs/), else outputs/logs."""
    installed = root.parent / "logs"
    d = installed if (root.parent / "venv").is_dir() else root / "outputs" / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def child_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
    env.update(
        YOLO_OFFLINE="1",
        PYTHONUNBUFFERED="1",
        PYTHONPATH=str(PROJECT_ROOT / "src"),
        HBU_CLIENT="1",
    )
    env.setdefault("HBU_VLM__BACKENDS", '["mock"]')  # client installs: the VLM stays offline unless set on purpose
    return env


def commands(python: str = sys.executable) -> dict[str, list[str]]:
    """The service, bound to 127.0.0.1 (the API, which also serves the client at /app/)."""
    py = python.replace("pythonw.exe", "python.exe")
    return {
        "api": [
            py, "-m", "uvicorn", "hbu.app.api:app", "--host", HOST, "--port", str(API_PORT), "--log-level", "warning"
        ],
    }  # fmt: skip


def http(method: str, url: str, timeout: float = 5.0) -> Any:
    req = urllib.request.Request(url, method=method, data=b"" if method == "POST" else None)
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (localhost only)
        body = r.read()
    try:
        return json.loads(body)
    except ValueError:
        return body.decode(errors="replace")


def healthy(url: str) -> bool:
    try:
        http("GET", url, timeout=3)
        return True
    except (urllib.error.URLError, OSError, ValueError):
        return False


def setup_done() -> bool:
    p = PROJECT_ROOT / "configs" / "client_state.local.json"
    try:
        return bool(json.loads(p.read_text(encoding="utf-8")).get("setup_done"))
    except (OSError, ValueError):
        return False


class Service:
    def __init__(self, name: str, cmd: list[str], health: str, logdir: Path) -> None:
        self.name, self.cmd, self.health, self.logdir = name, cmd, health, logdir
        self.proc: subprocess.Popen | None = None
        self.restarts = 0
        self.failures = 0
        self.next_start = 0.0
        self.started = 0.0

    def start(self) -> None:
        out = open(self.logdir / f"{self.name}.log", "ab")  # noqa: SIM115 (kept open for the child)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.proc = subprocess.Popen(self.cmd, cwd=PROJECT_ROOT, env=child_env(), stdout=out, stderr=out,
                                     stdin=subprocess.DEVNULL, creationflags=flags)  # fmt: skip
        self.started = time.monotonic()
        self.failures = 0
        log.info("started %s (pid %s)", self.name, self.proc.pid)

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def check(self) -> bool:
        """True if (re)started now."""
        now = time.monotonic()
        dead = self.proc is None or self.proc.poll() is not None
        if not dead and now - self.started > 90:  # give a cold start time to load
            self.failures = 0 if healthy(self.health) else self.failures + 1
            dead = self.failures >= 3
        if not dead or now < self.next_start:
            return False
        code = None if self.proc is None else self.proc.poll()
        log.warning("%s is not running (exit %s, %d health failures): restarting", self.name, code, self.failures)
        self.stop()
        self.restarts += 1
        self.next_start = now + min(60.0, 2.0 ** min(self.restarts, 6))
        self.start()
        return True


def wait_healthy(url: str, timeout: float) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if healthy(url):
            return True
        time.sleep(1.0)
    return False


def start_monitor() -> None:
    if not setup_done():
        log.info("setup not done yet: the monitor starts after the setup wizard")
        return
    try:
        s = http("POST", f"{API}/setup/reload?start=true", timeout=60)
        log.info("monitor started on %s", s.get("source"))
    except (urllib.error.URLError, OSError) as exc:
        log.warning("could not start the monitor: %s", exc)


def pid_file(logdir: Path) -> Path:
    return logdir / "launcher.pid"


def stop_running(logdir: Path) -> bool:
    p = pid_file(logdir)
    if not p.is_file():
        return False
    try:
        pids = json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        pids = {}
    for pid in [pids.get("launcher"), *pids.get("children", [])]:
        if pid:
            with contextlib.suppress(OSError):
                os.kill(int(pid), signal.SIGTERM)
    p.unlink(missing_ok=True)
    return True


def run(open_browser: bool = True, duration: float = 0.0) -> int:
    logdir = logs_dir()
    if healthy(f"{API}/health"):
        log.info("already running: opening the browser")
        if open_browser:
            webbrowser.open(BROWSER_URL)
        return 0
    cmds = commands()
    services = [Service("api", cmds["api"], f"{API}/health", logdir)]
    for s in services:
        s.start()
    pid_file(logdir).write_text(
        json.dumps({"launcher": os.getpid(), "children": [s.proc.pid for s in services if s.proc]}), encoding="utf-8"
    )
    stop = {"now": False}

    def _quit(*_: Any) -> None:
        stop["now"] = True

    signal.signal(signal.SIGTERM, _quit)
    signal.signal(signal.SIGINT, _quit)
    if wait_healthy(f"{API}/health", 180):
        start_monitor()
        if open_browser:
            webbrowser.open(BROWSER_URL)
    t0, reconnecting_since = time.monotonic(), None
    try:
        while not stop["now"] and not (duration and time.monotonic() - t0 >= duration):
            time.sleep(5.0)
            if services[0].check():
                wait_healthy(f"{API}/health", 180)
                start_monitor()
            try:
                s = http("GET", f"{API}/live/status")
            except (urllib.error.URLError, OSError):
                continue
            if s.get("wanted") and not s.get("running"):
                log.warning("the monitor stopped unexpectedly: restarting it")
                start_monitor()
            if s.get("camera") == "reconnecting":
                reconnecting_since = reconnecting_since or time.monotonic()
                if time.monotonic() - reconnecting_since > CAMERA_GRACE_S:
                    log.warning("camera disconnected for over %.0f s: restarting the monitor", CAMERA_GRACE_S)
                    start_monitor()
                    reconnecting_since = None
            else:
                reconnecting_since = None
            pid_file(logdir).write_text(
                json.dumps({"launcher": os.getpid(), "children": [x.proc.pid for x in services if x.proc]}),
                encoding="utf-8",
            )
    finally:
        for s in services:
            s.stop()
        pid_file(logdir).unlink(missing_ok=True)
        log.info("stopped")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stop", action="store_true", help="stop a running launcher and its services")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--duration", type=float, default=0.0, help="stop after N seconds (tests)")
    args = ap.parse_args()
    logdir = logs_dir()
    handler = RotatingFileHandler(logdir / "launcher.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    handlers: list[logging.Handler] = [handler]
    if sys.stdout is not None:  # pythonw has no console
        handlers.append(logging.StreamHandler())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers)
    if args.stop:
        print("Stopped." if stop_running(logdir) else "HBU Monitor was not running.")
        return 0
    return run(open_browser=not args.no_browser, duration=args.duration)


if __name__ == "__main__":
    sys.exit(main())

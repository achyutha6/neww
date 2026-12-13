"""Routes for the React client (``/app/``): settings, finishing setup, samples, guides, and the
built web app itself.

The client is a static React build in ``hbu/app/web`` (made from ``frontend/`` with
``npm run build`` on the development PC); the installed app serves it from here, so the client
PC needs no Node.js and no internet. Everything else the client uses already exists in the API
(``/live/*``, ``/task/*``, ``/behaviour/*``, ``/setup/*``, ``/analyze/*``, ``/jobs/*``).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from hbu.app.settings_store import (
    client_state,
    save_client_state,
    save_local_settings,
    set_autostart,
    validate_timers,
)
from hbu.config import PROJECT_ROOT, Config
from hbu.safety.config import safety_config

WEB_DIR = Path(__file__).resolve().parent / "web"
DISCLAIMER = (
    "Assistive aid, not a medical device: it can miss falls or raise false alarms, needs the whole body in "
    "view, and needs the consent of anyone filmed. Nothing is recorded; one snapshot is kept at an alarm."
)


class SettingsIn(BaseModel):
    person_name: str | None = Field(None, max_length=80)
    camera_name: str | None = Field(None, max_length=80)
    camera_index: int | None = Field(None, ge=0, le=9)
    check_in_s: float | None = None
    pre_alarm_s: float | None = None
    alarm_s: float | None = None


class FinishIn(BaseModel):
    autostart: bool = False


def launcher_target() -> tuple[Path, Path, str]:
    """What the auto-start shortcut runs (the installed venv's pythonw)."""
    pyw = PROJECT_ROOT.parent / "venv" / "Scripts" / "pythonw.exe"
    if not pyw.is_file():
        pyw = Path(sys.executable).with_name("pythonw.exe")
    return pyw, PROJECT_ROOT, "-m hbu.app.launcher"


def settings_view(cfg: Config) -> dict[str, Any]:
    s = safety_config(cfg)
    tl = s.fall.timeline
    state = client_state(cfg)
    return {
        "person_name": s.alerts.person_name,
        "camera_name": s.alerts.camera_name,
        "camera_index": s.live.camera_index,
        "check_in_s": tl.check_in_s,
        "pre_alarm_s": tl.pre_alarm_s,
        "alarm_s": tl.alarm_s,
        "setup_done": bool(state.get("setup_done")),
        "autostart": bool(state.get("autostart")),
        "disclaimer": DISCLAIMER,
    }


def add_client_routes(app: FastAPI, cfg: Config, monitor: Any) -> None:
    @app.get("/settings")
    def get_settings() -> dict[str, Any]:
        return settings_view(cfg)

    @app.post("/settings")
    def post_settings(body: SettingsIn) -> dict[str, Any]:
        """Save names, the camera and the fall timers to configs/safety.local.yaml."""
        cur = settings_view(cfg)
        upd: dict[str, Any] = {}
        alerts = {}
        if body.person_name is not None:
            alerts["person_name"] = body.person_name.strip() or "the person"
        if body.camera_name is not None:
            alerts["camera_name"] = body.camera_name.strip() or "Living room"
        if alerts:
            upd["alerts"] = alerts
        if body.camera_index is not None:
            upd["live"] = {"camera_index": body.camera_index}
        timers = [body.check_in_s, body.pre_alarm_s, body.alarm_s]
        if any(t is not None for t in timers):
            c, p, a = (
                cur[k] if v is None else v
                for k, v in zip(("check_in_s", "pre_alarm_s", "alarm_s"), timers, strict=True)
            )
            err = validate_timers(c, p, a)
            if err:
                raise HTTPException(400, err)
            upd["fall"] = {"timeline": {"check_in_s": float(c), "pre_alarm_s": float(p), "alarm_s": float(a)}}
        if upd:
            save_local_settings(cfg, upd)
        return settings_view(cfg)

    @app.post("/setup/finish")
    def setup_finish(body: FinishIn) -> dict[str, Any]:
        """End of the wizard: auto-start choice, setup done, start monitoring with the saved settings."""
        target, workdir, args = launcher_target()
        ok = set_autostart(body.autostart, target, workdir, args)
        save_client_state(cfg, setup_done=True, autostart_asked=True, autostart=body.autostart and ok)
        m = monitor()
        m.reload_settings()
        status = m.start(str(m.scfg.live.camera_index))
        return {"settings": settings_view(cfg), "autostart_ok": ok, "running": bool(status.get("running", True))}

    @app.get("/samples")
    def samples() -> list[dict[str, str]]:
        """Bundled SYNTHETIC sessions with the routine each one follows."""
        from hbu.synthetic import sample_names, scenario_task, split_sample

        out = []
        for name in sample_names():
            scenario, variant = split_sample(name)
            out.append({"name": name, "scenario": scenario, "variant": variant, "routine": scenario_task(scenario)})
        return out

    docs = PROJECT_ROOT / "docs" / "client"

    @app.get("/guides")
    def guides() -> list[str]:
        return sorted(p.stem for p in docs.glob("*.md")) if docs.is_dir() else []

    @app.get("/guides/{name}")
    def guide(name: str) -> dict[str, str]:
        path = docs / f"{Path(name).name}.md"
        if not path.is_file():
            raise HTTPException(404, "No such guide")
        return {"name": path.stem, "markdown": path.read_text(encoding="utf-8")}

    # the React client: /app/ (index.html for any client route), / redirects to it
    if (WEB_DIR / "index.html").is_file():
        app.mount("/app/assets", StaticFiles(directory=WEB_DIR / "assets", check_dir=False), name="app-assets")

        @app.get("/app", include_in_schema=False)
        @app.get("/app/{path:path}", include_in_schema=False)
        def client_app(path: str = "") -> FileResponse:
            f = (WEB_DIR / path).resolve()
            if path and f.is_file() and WEB_DIR in f.parents:
                return FileResponse(f)
            return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})

        @app.get("/", include_in_schema=False)
        def root() -> RedirectResponse:
            return RedirectResponse("/app/")

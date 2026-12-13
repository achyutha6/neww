"""The React client's API: settings, finishing setup, samples, guides, and serving the built app."""

from __future__ import annotations

import shutil

import pytest
from fastapi.testclient import TestClient

from hbu.alerts import MockPlayer, MockSink
from hbu.app import client_api
from hbu.live.monitor import LiveMonitor
from hbu.pose.estimator import MockPoseEstimator


@pytest.fixture
def client(cfg, tmp_path, monkeypatch):
    (tmp_path / "configs").mkdir()
    shutil.copy(cfg.path(cfg.safety_file), tmp_path / "configs" / "safety.yaml")
    c = cfg.model_copy(update={"root": tmp_path})
    from hbu.safety.config import safety_config

    scfg = safety_config(c).updated({"alerts": {"dir": str(tmp_path / "alerts")}})
    m = LiveMonitor(c, scfg, estimator=MockPoseEstimator([]), player=MockPlayer(), sinks=[MockSink()],
                    speak=lambda _: None)  # fmt: skip
    monkeypatch.setattr(client_api, "set_autostart", lambda *a, **k: True)
    from hbu.app.api import create_app

    with TestClient(create_app(c, live=m, env_file=tmp_path / "none.env")) as tc:
        yield tc, m, c
    m.close()


def test_settings_roundtrip_and_timer_validation(client):
    c, _, cfg = client
    s = c.get("/settings").json()
    assert (
        s["check_in_s"] == 10
        and s["alarm_s"] == 60
        and s["setup_done"] is False
        and "not a medical device" in s["disclaimer"]
    )
    s = c.post("/settings", json={"person_name": "Rose", "camera_name": "Kitchen", "camera_index": 1,
                                  "check_in_s": 5, "pre_alarm_s": 20, "alarm_s": 40}).json()  # fmt: skip
    assert (s["person_name"], s["camera_name"], s["camera_index"], s["alarm_s"]) == ("Rose", "Kitchen", 1, 40)
    assert "Rose" in (cfg.path("configs") / "safety.local.yaml").read_text(encoding="utf-8")
    r = c.post("/settings", json={"check_in_s": 50, "pre_alarm_s": 20, "alarm_s": 40})
    assert r.status_code == 400 and "increase" in r.json()["detail"]
    assert c.post("/settings", json={"camera_index": 12}).status_code == 422


def test_finish_marks_setup_done_and_starts_monitoring(client, monkeypatch):
    c, m, _ = client
    started = []
    monkeypatch.setattr(m, "start", lambda spec: started.append(spec) or {"running": True})
    r = c.post("/setup/finish", json={"autostart": True}).json()
    assert r["settings"]["setup_done"] is True and r["settings"]["autostart"] is True and started == ["0"]


def test_samples_and_guides(client):
    c, _, _ = client
    samples = c.get("/samples").json()
    names = {s["name"]: s["routine"] for s in samples}
    assert names["tea_normal"] == "make_tea" and names["brush_skip_brush"] == "brush_teeth"
    guides = c.get("/guides").json()
    assert "USER_GUIDE" in guides and "LIMITATIONS" in guides
    assert c.get("/guides/USER_GUIDE").json()["markdown"].startswith("#")
    assert c.get("/guides/..%2Fsecret").status_code == 404


@pytest.mark.skipif(not (client_api.WEB_DIR / "index.html").is_file(), reason="React client not built")
def test_the_react_client_is_served(client):
    c, _, _ = client
    r = c.get("/", follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"] == "/app/"
    page = c.get("/app/")
    assert page.status_code == 200 and '<div id="root">' in page.text
    asset = next(client_api.WEB_DIR.glob("assets/*.js")).name
    assert c.get(f"/app/assets/{asset}").status_code == 200
    assert c.get("/app/history").text == page.text  # client routes fall back to index.html
    assert c.get("/app/../api.py").status_code in (200, 404) and "def create_app" not in c.get("/app/../api.py").text


def test_the_built_client_never_sends_email_or_promises_outside_help():
    js = "".join(p.read_text(encoding="utf-8") for p in client_api.WEB_DIR.glob("assets/*.js"))
    if not js:
        pytest.skip("React client not built")
    assert "test-email" not in js and "SMTP" not in js
    assert "Help has been alerted" not in js and "call for help" not in js.lower()

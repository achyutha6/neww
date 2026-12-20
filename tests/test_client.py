"""Client install pieces: settings store (.env, local settings, timers), system-check helpers,
launcher commands (127.0.0.1, offline), setup API helpers, watchdog flags, client UI."""

from __future__ import annotations

import shutil

import numpy as np
import pytest

from hbu.app.settings_store import (
    client_state,
    save_client_state,
    save_local_settings,
    validate_timers,
)
from hbu.app.system_check import parse_sleep, recommend
from hbu.safety.config import local_settings_path, safety_config


@pytest.fixture
def local_cfg(cfg, tmp_path):
    """A config whose project root is a temp folder (configs copied), so nothing real is changed."""
    (tmp_path / "configs").mkdir()
    shutil.copy(cfg.path(cfg.safety_file), tmp_path / "configs" / "safety.yaml")
    return cfg.model_copy(update={"root": tmp_path})


def test_old_settings_with_email_keys_still_load(tmp_path, cfg):
    """Email was removed; a safety.local.yaml saved by an older version must still load."""
    from hbu.safety.config import load_safety_config

    local = tmp_path / "safety.yaml"
    local.write_text(
        "alerts:\n  email: true\n  retry_base_s: 5\n  timeout_s: 20\n  person_name: Rose\n", encoding="utf-8"
    )
    s = load_safety_config(local)
    assert s.alerts.person_name == "Rose"
    from hbu.live.monitor import LiveMonitor

    m = LiveMonitor(cfg, s.updated({"alerts": {"dir": str(tmp_path / "alerts")}}))
    assert [type(x).__name__ for x in m.sinks] == ["JsonlSink"]  # the alert log only, no email
    m.close()


def test_local_settings_override_and_validate(local_cfg):
    save_local_settings(local_cfg, {"alerts": {"person_name": "Rose"}, "fall": {"timeline": {"alarm_s": 90.0}}})
    save_local_settings(local_cfg, {"live": {"camera_index": 1}})
    s = safety_config(local_cfg)
    assert s.alerts.person_name == "Rose" and s.fall.timeline.alarm_s == 90 and s.live.camera_index == 1
    assert s.fall.timeline.check_in_s == 10  # untouched defaults from safety.yaml
    assert local_settings_path(local_cfg.path(local_cfg.safety_file)).name == "safety.local.yaml"
    with pytest.raises(ValueError):
        save_local_settings(local_cfg, {"fall": {"timeline": {"alarm_seconds": 1}}})


def test_client_state(local_cfg):
    assert client_state(local_cfg) == {}
    save_client_state(local_cfg, setup_done=True, autostart=False)
    assert client_state(local_cfg) == {"setup_done": True, "autostart": False}


@pytest.mark.parametrize(
    "timers,ok", [((10, 30, 60), True), ((30, 10, 60), False), ((0, 30, 60), False), ((10, 30, 900), False)]
)
def test_validate_timers(timers, ok):
    assert (validate_timers(*timers) is None) == ok


def test_recommend_from_measured_fps():
    assert recommend({416: 9.0, 320: 14.0}) == {
        "pose_imgsz": 416,
        "max_process_fps": 7.2,
        "measured_fps": 9.0,
        "too_slow": False,
    }
    slow = recommend({416: 2.5, 320: 4.5})
    assert slow["pose_imgsz"] == 320 and slow["max_process_fps"] == 3.6
    very_slow = recommend({416: 0.8, 320: 1.5})
    assert very_slow["too_slow"] and very_slow["max_process_fps"] == 2.0


def test_parse_powercfg_sleep():
    out = "    Current AC Power Setting Index: 0x00000384\n    Current DC Power Setting Index: 0x00000000\n"
    assert parse_sleep(out) == {"AC": 900, "DC": 0}


def test_launcher_binds_localhost_and_stays_offline(monkeypatch):
    from hbu.app import launcher

    monkeypatch.setenv("HF_TOKEN", "hf_dummy")
    cmds = launcher.commands("C:/HBU/venv/Scripts/pythonw.exe")
    assert cmds["api"][0].endswith("python.exe") and "127.0.0.1" in cmds["api"]
    assert set(cmds) == {"api"}  # one local service: the API also serves the React client
    env = launcher.child_env()
    assert env["YOLO_OFFLINE"] == "1"
    assert "HF_TOKEN" not in env and env["HBU_VLM__BACKENDS"] == '["mock"]'
    assert launcher.BROWSER_URL == "http://localhost:8000/app/"


def test_body_visibility():
    from hbu.app.api import body_visibility
    from hbu.synthetic.skeleton import POSES, keypoints

    assert body_visibility(keypoints(POSES["stand"])) == []
    k = keypoints(POSES["stand"])
    k[[15, 16], 2] = 0.0
    assert body_visibility(k) == ["feet"]
    assert body_visibility(None) == ["head", "shoulders", "hips", "knees", "feet"]


def test_monitor_wanted_flag(cfg, tmp_path):
    from hbu.alerts import MockPlayer, MockSink
    from hbu.live.camera import FakeCamera
    from hbu.live.monitor import LiveMonitor
    from hbu.pose.estimator import MockPoseEstimator
    from hbu.safety.config import load_safety_config

    scfg = load_safety_config(cfg.path(cfg.safety_file)).updated({"alerts": {"dir": str(tmp_path)}})
    m = LiveMonitor(cfg, scfg, estimator=MockPoseEstimator([]), player=MockPlayer(), sinks=[MockSink()])
    img = np.full((48, 64, 3), 100, np.uint8)
    m.start(FakeCamera([img] * 5, live=False))
    assert m.wanted and m.status()["wanted"]
    m.stop()
    assert not m.wanted and m.status()["wanted"] is False
    m.close()


def test_setup_routes_without_camera(cfg, tmp_path):
    from fastapi.testclient import TestClient

    from hbu.alerts import MockPlayer, MockSink
    from hbu.app.api import create_app
    from hbu.live.monitor import LiveMonitor
    from hbu.pose.estimator import MockPoseEstimator
    from hbu.safety.config import load_safety_config

    scfg = load_safety_config(cfg.path(cfg.safety_file)).updated({"alerts": {"dir": str(tmp_path)}})
    m = LiveMonitor(cfg, scfg, estimator=MockPoseEstimator([]), player=MockPlayer(), sinks=[MockSink()])
    with TestClient(create_app(cfg, live=m, env_file=tmp_path / "none.env")) as c:
        assert c.post("/setup/release").json() == {"released": True}
        assert c.get("/setup/system-check").json()["warnings"] == []


def test_client_ui_first_run_opens_setup(cfg, tmp_path, monkeypatch):
    """First run (no Setup done yet) opens the Setup tab. Runs on a temporary copy of configs/
    without this folder's *.local.* files, so it does not depend on (or touch) local settings."""
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    import hbu.config

    shutil.copytree(cfg.path("configs"), tmp_path / "configs", ignore=shutil.ignore_patterns("*.local.*"))
    first_run = cfg.model_copy(update={"root": tmp_path})
    monkeypatch.setattr(hbu.config, "load_config", lambda *a, **k: first_run)
    st.cache_resource.clear()  # client_ui caches its config
    try:
        at = AppTest.from_file("../src/hbu/app/client_ui.py", default_timeout=60).run()
    finally:
        st.cache_resource.clear()  # later tests get the real config again
    assert not list((tmp_path / "configs").glob("*.local.*"))  # nothing was written
    assert not at.exception
    labels = [t.label for t in at.tabs]
    assert labels == [
        "Live monitor",
        "Task assistant",
        "History",
        "Upload and results",
        "Setup",
        "System check",
        "Help",
    ]
    # no setup done in the temporary configs: the Setup tab opens first and shows the stepper
    assert any("1 Camera" in m.value for m in at.markdown)

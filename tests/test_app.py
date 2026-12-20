import json
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from hbu.app.api import create_app
from hbu.app.service import analyze_video, settings_overrides


@pytest.fixture
def client(cfg, tea_sample, monkeypatch):
    import hbu.app.api as api_mod

    monkeypatch.setattr(api_mod, "ensure_samples", lambda c, variants: {v: tea_sample for v in variants})
    app = create_app(cfg.updated({"video": {"max_frames": 60}, "assist": {"modalities": {"audio": False}}}))
    return TestClient(app)


def _wait(client, job_id, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = client.get(f"/jobs/{job_id}").json()
        if s["status"] in ("done", "failed"):
            return s
        time.sleep(0.2)
    raise AssertionError("job did not finish")


def test_health_and_version(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/version").json()["default_task"] == ""  # C1: no routine by default


@pytest.fixture
def mock_real_perception(monkeypatch):
    """Replace the real detector/hand models with scripted mocks (no downloads in tests)."""
    import hbu.factory as factory

    def fake_real(c, vocab):
        from hbu.perception.detector_tracker import MockDetectorTracker
        from hbu.perception.hand_pose import MockHandEstimator
        from hbu.perception.stage import RealPerceptionStage

        script = {i: [("person", [100, 0, 400, 480], 1), ("cup", [300, 300, 340, 350], 2)] for i in range(200)}
        return RealPerceptionStage(c, MockDetectorTracker(script, vocab), MockHandEstimator(c.hands), vocab)

    monkeypatch.setattr(factory, "build_real_perception", fake_real)


def test_upload_flow(client, tea_sample, mock_real_perception):
    with open(tea_sample, "rb") as fh:
        r = client.post("/analyze/video", files={"file": ("tea_normal.mp4", fh, "video/mp4")})
    assert r.status_code == 200
    job = r.json()["job_id"]
    status = _wait(client, job)
    assert status["status"] == "done", status
    res = client.get(f"/jobs/{job}/result").json()
    # the upload is stored under a new name (no sidecar), so real (here: mocked) perception ran
    assert res["meta"]["perception_source"] == "real"


def test_sample_flow(client):
    r = client.post("/analyze/sample", params={"variant": "normal"})
    job = r.json()["job_id"]
    assert _wait(client, job)["status"] == "done"
    res = client.get(f"/jobs/{job}/result").json()
    assert res["meta"]["synthetic_perception"] is True
    assert res["task"]["task_id"] == "make_tea"
    v = client.get(f"/jobs/{job}/video")
    assert v.status_code == 200 and len(v.content) > 1000
    log = client.get(f"/jobs/{job}/vlm_log")
    assert log.status_code == 200
    rows = [json.loads(line) for line in log.text.splitlines()]
    assert rows and {"prompt", "raw_response", "backend"} <= set(rows[0])
    assert client.get("/jobs/nope/vlm_log").status_code == 404


def test_rejects_bad_uploads(client):
    r = client.post("/analyze/video", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 415
    r = client.post("/analyze/video", files={"file": ("fake.mp4", b"not a video", "video/mp4")})
    assert r.status_code == 400
    assert client.get("/jobs/doesnotexist").status_code == 404


def test_websocket_stream_with_mock_perception(cfg, mock_real_perception):
    client = TestClient(create_app(cfg))
    ok, jpg = cv2.imencode(".jpg", np.zeros((480, 640, 3), np.uint8))
    with client.websocket_connect("/stream?annotate=1") as ws:
        for _ in range(3):
            ws.send_bytes(jpg.tobytes())
            msg = ws.receive_json()
        assert msg["frame_idx"] == 2 and msg["annotated_jpeg"]
        assert msg["task"] is None  # C1: no routine by default
    with client.websocket_connect("/stream?task=make_tea") as ws:  # a routine still works when named
        ws.send_bytes(jpg.tobytes())
        assert ws.receive_json()["task"]["task_id"] == "make_tea"


def test_analyze_video_service(cfg, tea_sample, tmp_path):
    c = cfg.updated(
        {**settings_overrides(task="make_tea", prompt_mode="static", audio=False), "video": {"max_frames": 90}}
    )
    result, data = analyze_video(c, tea_sample, tmp_path / "run")
    assert data["meta"]["prompt_mode"] == "static"
    assert result.frames == 90

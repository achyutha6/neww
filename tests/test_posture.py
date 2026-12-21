"""Step 11 (requirement 3): steadier skeleton by key-point smoothing (never for the fall logic) and
partly visible bodies stated, not guessed."""

from __future__ import annotations

import numpy as np

from hbu.alerts import MockPlayer, MockSink
from hbu.live.monitor import LiveMonitor
from hbu.pose.actions import BodyActionRecognizer
from hbu.pose.estimator import MockPoseEstimator
from hbu.pose.keypoints import KeypointSmoother, missing_parts, visibility_text
from hbu.safety.config import load_safety_config
from hbu.schemas import BBox, PersonState
from hbu.synthetic.skeleton import scenario as skeleton


def standing(cx=200.0, top=50.0, h=300.0):
    k = np.zeros((17, 3))
    ys = [0, -5, -5, 0, 0, 60, 60, 110, 110, 160, 160, 160, 160, 230, 230, 300, 300]
    xs = [0, -5, 5, -10, 10, -30, 30, -35, 35, -38, 38, -20, 20, -20, 20, -20, 20]
    for i in range(17):
        k[i] = (cx + xs[i], top + ys[i] * h / 300, 0.9)
    return k


def test_smoothing_steadies_jitter_but_keeps_a_fast_movement():
    rng = np.random.default_rng(0)
    sm = KeypointSmoother(alpha=0.4)
    box = BBox(150, 50, 250, 350)
    raw, out = [], []
    for _ in range(60):
        k = standing()
        k[:, :2] += rng.normal(0, 4, (17, 2))
        raw.append(k[9, 0])
        out.append(sm.smooth([PersonState(1, box, pose=k)])[0].pose[9, 0])
    assert np.std(out[10:]) < 0.7 * np.std(raw[10:])
    jumped = standing(top=250.0)  # 200 px down at once (more than 0.3 body heights): taken as is
    got = sm.smooth([PersonState(1, box, pose=jumped)])[0].pose
    assert np.allclose(got[:, :2], jumped[:, :2])
    assert KeypointSmoother(alpha=1.0).smooth([PersonState(2, box, pose=jumped)])[0].pose is jumped  # off


def test_partly_visible_bodies_are_stated():
    k = standing()
    assert missing_parts(k) == [] and visibility_text([]) == ""
    k[11:, 2] = 0.0  # hips, knees and ankles out of view (sitting at a desk, close to the camera)
    assert missing_parts(k) == ["hips", "legs"]
    assert visibility_text(missing_parts(k)) == "partly visible: hips and legs not visible"
    assert visibility_text(missing_parts(None)) == "not visible"


def test_no_legs_in_view_gives_unclear_not_a_guessed_standing():
    rec = BodyActionRecognizer(mode="rules")
    full, upper = standing(), standing()
    upper[11:, 2] = 0.0
    box = BBox(150, 50, 250, 350)
    for i in range(10):
        a = rec.update([PersonState(1, box, pose=full), PersonState(2, box, pose=upper)], i * 0.2, i)
    assert a[1] == "standing" and a[2] == "unclear"


def _run(cfg, tmp_path, smoothing: float):
    s = load_safety_config(cfg.path(cfg.safety_file)).updated(
        {"alerts": {"dir": str(tmp_path / f"a{smoothing}")}, "live": {"keypoint_smoothing": smoothing}}
    )
    m = LiveMonitor(cfg, s, estimator=MockPoseEstimator([]), player=MockPlayer(), sinks=[MockSink()],
                    speak=lambda _: None)  # fmt: skip
    for f in skeleton("fall_still", 10):
        if f.t > 70:
            break
        m.process(None, f.t, [] if f.keypoints is None else [PersonState(1, f.bbox, pose=f.keypoints)])
    states = [(e["t"], e["state"]) for e in m.log if e.get("state")]
    st = m.status()
    m.close()
    return states, st


def test_fall_detection_is_unchanged_by_smoothing(cfg, tmp_path):
    raw, _ = _run(cfg, tmp_path, 1.0)
    smoothed, st = _run(cfg, tmp_path, 0.5)
    assert smoothed == raw and any(s == "ALARM" for _, s in raw)  # SYNTHETIC fall: same states, same times
    assert "visibility" in st["persons"][0]

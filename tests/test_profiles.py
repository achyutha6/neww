"""Step 9 (requirement 12): speed profiles fill in model sizes, input sizes and rates; explicit
settings always win; the benchmark can switch the profile."""

from __future__ import annotations

import pytest

from hbu.alerts import MockPlayer, MockSink
from hbu.live.monitor import LiveMonitor
from hbu.pose.estimator import MockPoseEstimator
from hbu.safety.config import PROFILES, load_safety_config


def write(tmp_path, text: str):
    p = tmp_path / "safety.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_default_profile_is_low_and_tuned_for_this_laptop(tmp_path):
    s = load_safety_config(write(tmp_path, "fall: {}\n"))
    assert s.performance.profile == "low"
    assert s.performance.pose_model == "yolov8n-pose.pt" and s.performance.detector_model == "yolov8n.pt"
    assert s.live.pose_imgsz == 416 and s.behaviour.scan_interval_s == 3 and s.tasks.analysis_imgsz == 320


@pytest.mark.parametrize("name", sorted(PROFILES))
def test_each_profile_sets_its_values(tmp_path, name):
    s = load_safety_config(write(tmp_path, f"performance: {{profile: {name}}}\n"))
    for path, value in PROFILES[name].items():
        section, key = path.split(".")
        assert getattr(getattr(s, section), key) == value


def test_explicit_settings_override_the_profile(tmp_path):
    p = write(tmp_path, "performance: {profile: high, detector_model: yolov8n.pt}\nlive: {pose_imgsz: 320}\n")
    (tmp_path / "safety.local.yaml").write_text("behaviour: {scan_interval_s: 5}\n", encoding="utf-8")
    s = load_safety_config(p)
    assert s.live.pose_imgsz == 320 and s.behaviour.scan_interval_s == 5  # explicit, also the local file
    assert s.performance.detector_model == "yolov8n.pt" and s.performance.pose_model == "yolov8s-pose.pt"
    assert load_safety_config(p, profile="low").performance.pose_model == "yolov8n-pose.pt"  # --profile


def test_unknown_profile_is_refused(tmp_path):
    with pytest.raises(ValueError, match="performance.profile"):
        load_safety_config(write(tmp_path, "performance: {profile: turbo}\n"))


def test_monitor_uses_the_profile_models(cfg, tmp_path):
    s = load_safety_config(write(tmp_path, "performance: {profile: balanced}\n"))
    m = LiveMonitor(cfg, s, estimator=MockPoseEstimator([]), player=MockPlayer(), sinks=[MockSink()],
                    speak=lambda _: None)  # fmt: skip
    assert m.cfg.detector.model == "yolov8s.pt" and m.cfg.pose.model == "yolov8n-pose.pt"
    m.close()

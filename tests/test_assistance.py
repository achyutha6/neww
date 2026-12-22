"""Step 16 (requirement 9, Q8): assistance without routines describes the activity and names the
objects; assist.output speech | text | both governs the voice live and in videos; reminders kept."""

from __future__ import annotations

from hbu.alerts import MockPlayer, MockSink
from hbu.assist.feedback import FeedbackManager
from hbu.live.behaviour import SeenObject
from hbu.live.monitor import LiveMonitor
from hbu.pose.estimator import MockPoseEstimator
from hbu.safety.config import load_safety_config
from hbu.schemas import BBox, PersonState


def monitor(cfg, tmp_path, output="both"):
    clock = {"t": 0.0}
    s = load_safety_config(cfg.path(cfg.safety_file)).updated({"alerts": {"dir": str(tmp_path / output)}})
    c = cfg.updated({"assist": {"output": output}})
    m = LiveMonitor(c, s, estimator=MockPoseEstimator([]), player=MockPlayer(), sinks=[MockSink()],
                    speak=lambda _: None, clock=lambda: clock["t"])  # fmt: skip
    m.spoken = []
    m._speak_task = m.spoken.append
    return m, clock


def test_live_description_names_activity_objects_and_place(cfg, tmp_path):
    m, clock = monitor(cfg, tmp_path)
    assert m.describe() == ""  # nothing detected: nothing said
    m.persons = [PersonState(1, BBox(0, 0, 100, 300))]
    m.person_actions = {1: "sitting"}
    scan = [SeenObject("dining table", 0.8, BBox(100, 300, 540, 470), 0.0),
            SeenObject("cup", 0.9, BBox(200, 270, 240, 310), 0.0)]  # fmt: skip
    for _ in range(3):
        clock["t"] += 1
        m._scan_result(clock["t"], scan)
    text = m.status()["description"]
    assert text == "You are sitting. Around you: a dining table and a cup on the dining table."
    m.person_actions = {1: "unclear"}
    m.visibility = {1: "partly visible: hips and legs not visible"}
    m.behaviour.current = "unclear"  # as on the real webcam (2026-12-23): it said "You are unclear."
    assert m.describe().startswith("I can't tell your posture: hips and legs not visible.")
    assert "You are unclear" not in m.describe()
    m.close()


def test_reminders_follow_the_output_setting(cfg, tmp_path):
    m, _ = monitor(cfg, tmp_path, "text")
    m._behaviour_say("Time for a short break.")
    m._lane_say("You are stirring.")
    assert m.spoken == [] and m.status()["finder"]["messages"][-1]["text"] == "Time for a short break."
    m.close()
    m, _ = monitor(cfg, tmp_path, "speech")
    m._behaviour_say("Time for a short break.")
    m._lane_say("You are stirring.")
    assert m.spoken == ["Time for a short break.", "You are stirring."]
    m.close()


def test_video_prompts_follow_the_output_setting(cfg):
    def mods(output):
        return FeedbackManager(cfg.assist.model_copy(update={"output": output}))._modalities()

    assert set(mods("both")) == {"text", "audio", "visual"}
    assert "audio" not in mods("text") and "text" in mods("text")
    assert "text" not in mods("speech") and "audio" in mods("speech")

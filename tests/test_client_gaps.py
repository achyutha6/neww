"""Gaps found when checking docs/CLIENT_REQUIREMENTS.pdf item by item: posture with only the upper body in
view (3), live hand positions and movements (4), picked up / put down live (6), extra objects in analysed
videos (2, reference scenario), the scene sentence "The person is cutting vegetables and preparing food."
(10, reference scenario), and prompts and observations kept in the records (11)."""

from __future__ import annotations

import numpy as np

from hbu.alerts import MockPlayer, MockSink
from hbu.assist.strings import Strings
from hbu.assist.summary import scene_sentence, summarize
from hbu.live.behaviour import SeenObject
from hbu.live.monitor import LiveMonitor
from hbu.perception.around import HandWatcher
from hbu.perception.detector_tracker import MockDetectorTracker
from hbu.perception.hand_pose import MockHandEstimator
from hbu.perception.stage import RealPerceptionStage
from hbu.perception.vocabulary import load_vocabulary
from hbu.pose.actions import BodyActionRecognizer
from hbu.pose.estimator import MockPoseEstimator
from hbu.safety.config import load_safety_config
from hbu.schemas import BBox, FrameContext, PersonState
from hbu.synthetic.skeleton import POSES, keypoints


def person(wrist=(320.0, 260.0)) -> PersonState:
    k = np.zeros((17, 3))
    k[:, 2] = 0.9
    k[:, 0], k[:, 1] = 250, 300
    k[0, :2] = (250, 120)  # nose
    k[11, :2], k[12, :2] = (235, 300), (265, 300)  # hips
    k[10, :2] = wrist  # right wrist
    k[9, :2] = (230, 330)  # left wrist, low
    return PersonState(1, BBox(200, 100, 300, 400), pose=k)


def test_upper_body_only_is_unclear_not_bending():
    rec = BodyActionRecognizer(mode="rules")
    k = keypoints(POSES["bend"])
    k[13:, 2] = 0.0  # knees and ankles out of view: sitting close to the camera
    vis = k[k[:, 2] > 0]
    p = PersonState(1, BBox(vis[:, 0].min(), vis[:, 1].min(), vis[:, 0].max(), vis[:, 1].max()), pose=k)
    for i in range(8):
        out = rec.update([p], i * 0.2, i)
    assert out[1] == "unclear"


def test_hand_positions_movement_and_holding():
    w = HandWatcher()
    phone = SeenObject("phone", 0.8, BBox(312, 250, 330, 280), 0.0)
    first = {h["side"]: h for h in w.hands(0.0, person(), [phone])}
    assert first["right"]["position"] == "at chest height" and first["right"]["holding"] == "phone"
    assert first["left"]["position"] == "low" and first["left"]["holding"] is None
    moved = {h["side"]: h for h in w.hands(0.5, person(wrist=(320.0, 90.0)), [])}
    assert moved["right"]["position"] == "above the head" and moved["right"]["moving"]
    assert not moved["left"]["moving"]


def test_picked_up_and_put_down_only_for_objects_in_view():
    w = HandWatcher()
    cup_in_hand = SeenObject("cup", 0.8, BBox(312, 250, 335, 280), 0.0)
    cup_on_table = SeenObject("cup", 0.8, BBox(400, 330, 425, 360), 0.0)
    assert w.scan_events(person(), [cup_in_hand]) == ["picked up the cup"]
    assert w.scan_events(person(), [cup_in_hand]) == []
    assert w.scan_events(person(), [cup_on_table]) == ["put down the cup"]
    w.scan_events(person(), [cup_in_hand])
    assert w.scan_events(person(), []) == []  # out of view: nothing claimed


def test_live_prompts_and_observations_are_recorded(cfg, tmp_path):
    s = load_safety_config(cfg.path(cfg.safety_file)).updated({"alerts": {"dir": str(tmp_path / "a")}})
    clock = {"t": 100.0}
    m = LiveMonitor(cfg, s, estimator=MockPoseEstimator([]), player=MockPlayer(), sinks=[MockSink()],
                    speak=lambda _: None, clock=lambda: clock["t"])  # fmt: skip
    m._speak_task = lambda text: None
    m.persons = [person()]
    for t in (1.0, 4.0):  # "visible" after 2 scans
        m._scan_result(t, [SeenObject("cup", 0.8, BBox(312, 250, 335, 280), 0.0)])
    m.where("keys")
    kinds = [(e["kind"], e["text"]) for e in m.log]
    assert ("observation", "picked up the cup") in kinds
    assert ("observation", "Around the person: a cup in the hand.") in kinds
    assert ("prompt", "I can't find your keys.") in kinds
    m.close()


def test_scene_sentence_of_the_reference_scenario(cfg):
    ev = [{"activity_label": "cutting", "start_frame": 0, "end_frame": 60},
          {"activity_label": "cooking", "start_frame": 61, "end_frame": 150}]  # fmt: skip
    assert scene_sentence(ev, 15, ["knife", "carrot", "cutting board"], 2.0) == (
        "The person is cutting vegetables and preparing food.")
    assert scene_sentence(ev, 15, ["knife"], 2.0) == "The person is cutting food and preparing food."
    assert scene_sentence([{"activity_label": "stirring", "start_frame": 0, "end_frame": 60}], 15, [], 2.0) == ""
    out = summarize(ev, 15, 151, {}, Strings(cfg.path(cfg.assist.strings_dir), "en"), objects=["carrot"])
    assert "The person is cutting vegetables and preparing food." in out["text"]


def test_analysed_videos_get_extra_objects(cfg):
    vocab = load_vocabulary(cfg)
    script = {i: [("person", [100, 50, 300, 450], 1), ("knife", [320, 300, 380, 310], 2)] for i in range(40)}
    stage = RealPerceptionStage(cfg, MockDetectorTracker(script, vocab), MockHandEstimator(cfg.hands), vocab)

    class Extra:
        calls = 0

        def available(self):
            return True

        def detect(self, frame):
            Extra.calls += 1
            return [SeenObject("cutting board", 0.7, BBox(300, 305, 480, 330), 0.0),
                    SeenObject("jacket", 0.6, BBox(110, 120, 290, 300), 0.0)]  # on the person: dropped

    stage._extra = Extra()
    stage.start(None, None)
    img = np.zeros((480, 640, 3), np.uint8)
    for i in range(30):  # 2 s of video at 15 fps
        ctx = FrameContext(i, i / 15, (640, 480))
        stage.process(ctx, img)
    labels = {o.label for o in ctx.objects}
    assert "cutting board" in labels and "jacket" not in labels and "knife" in labels
    assert Extra.calls == 2  # once per second of video, reused in between

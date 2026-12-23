"""Objects are "visible" only when seen in 2 of the last 3 scans (or by both detectors), else "possibly":
shown with a question mark, never described, listed or spoken. Photos: low confidence = "possibly"."""

from __future__ import annotations

import numpy as np

from hbu.alerts import MockPlayer, MockSink
from hbu.live.behaviour import SeenObject
from hbu.live.draw import GREY, draw_objects
from hbu.live.monitor import LiveMonitor
from hbu.photo import analyze_photo
from hbu.pose.estimator import MockPoseEstimator
from hbu.safety.config import load_safety_config
from hbu.schemas import BBox, PersonState


def monitor(cfg, tmp_path):
    clock = {"t": 10.0}
    s = load_safety_config(cfg.path(cfg.safety_file)).updated({"alerts": {"dir": str(tmp_path / "a")}})
    m = LiveMonitor(cfg, s, estimator=MockPoseEstimator([]), player=MockPlayer(), sinks=[MockSink()],
                    speak=lambda _: None, clock=lambda: clock["t"])  # fmt: skip
    m.persons = [PersonState(1, BBox(200, 100, 300, 400))]
    m.person_actions = {1: "standing"}
    return m, clock


def scan(m, clock, labels):
    clock["t"] += 3
    boxes = {"chair": (320, 250, 420, 400), "remote": (310, 200, 330, 215), "cup": (150, 300, 180, 340)}
    m._scan_result(clock["t"], [SeenObject(lab, 0.6, BBox(*boxes[lab]), 0.0) for lab in labels])


def test_one_scan_is_possibly_two_scans_are_visible(cfg, tmp_path):
    m, clock = monitor(cfg, tmp_path)
    scan(m, clock, ["chair"])
    st = m.status()
    assert st["possibly"] == ["chair"] and st["around"] == [] and "chair" not in st["description"]
    scan(m, clock, ["chair"])
    st = m.status()
    assert st["possibly"] == [] and [i["label"] for i in st["around"]] == ["chair"]
    m.close()


def test_a_flickering_false_label_is_never_described(cfg, tmp_path):
    m, clock = monitor(cfg, tmp_path)
    for labels in (["chair", "remote"], ["chair"], ["chair"], ["chair", "remote"], ["chair"]):
        scan(m, clock, labels)
        st = m.status()
        assert "remote" not in st["description"] and "remote" not in {i["label"] for i in st["around"]}
    assert "chair" in st["description"]
    m.close()


def test_possibly_is_drawn_grey_with_a_question_mark():
    img = np.zeros((240, 320, 3), np.uint8)
    draw_objects(img, [SeenObject("remote", 0.5, BBox(20, 60, 120, 160), 0.0, sure=False)])
    assert np.all(img == np.array(GREY, np.uint8), axis=2).any()


def test_photo_lists_low_confidence_objects_as_possibly(cfg):
    objs = [SeenObject("cup", 0.8, BBox(340, 300, 370, 340), 0.0), SeenObject("remote", 0.3, BBox(10, 10, 40, 30), 0.0)]
    out = analyze_photo(np.zeros((480, 640, 3), np.uint8), cfg, lambda img: [], lambda img: objs)
    assert out["possibly"] == ["remote"] and "Objects: a cup." in out["description"]
    assert "Possibly also (not clear): remote." in out["description"]
    assert [o["visible"] for o in out["objects"]] == [True, False]

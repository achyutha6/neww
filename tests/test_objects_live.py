"""Step 8 (addition A): every visible object. All 80 COCO classes with an exclude list, the live
object scan behind the fall-priority gate, labelled boxes on the live view (capped), and the
skeleton plus capped boxes in analysed videos."""

from __future__ import annotations

import numpy as np
import pytest

from hbu.alerts import MockPlayer, MockSink
from hbu.assist.overlay import Overlay
from hbu.live.behaviour import ObjectScanner, SeenObject
from hbu.live.draw import OBJECT, draw_live
from hbu.live.monitor import LiveMonitor
from hbu.perception.detector_tracker import class_ids
from hbu.pose.estimator import MockPoseEstimator
from hbu.safety.config import load_safety_config
from hbu.schemas import BBox, FrameContext, PersonState, Track

NAMES = {0: "person", 1: "bicycle", 2: "cup", 3: "cell phone", 4: "tv"}


@pytest.fixture
def scfg(cfg, tmp_path):
    return load_safety_config(cfg.path(cfg.safety_file)).updated({"alerts": {"dir": str(tmp_path / "alerts")}})


def test_defaults_detect_every_object_and_draw_the_skeleton(cfg, scfg):
    assert cfg.detector.all_classes and cfg.detector.exclude == [] and cfg.pose.enabled
    b = scfg.behaviour
    assert b.scan_all_classes and b.show_boxes and b.scan_interval_s == 3  # profile "low"
    assert cfg.overlay.max_object_labels > 0


def test_class_ids_all_classes_with_an_exclude_list(cfg):
    d = cfg.detector
    assert class_ids(NAMES, d.model_copy(update={"all_classes": True, "exclude": []})) is None  # every class
    keep = class_ids(NAMES, d.model_copy(update={"all_classes": True, "exclude": ["TV"]}), ("person",))
    assert keep == [1, 2, 3]
    listed = class_ids(NAMES, d.model_copy(update={"all_classes": False, "classes_of_interest": ["cup"]}))
    assert listed == [2]


def monitor(cfg, scfg, clock, **tasks):
    s = scfg.updated({"tasks": tasks}) if tasks else scfg
    return LiveMonitor(cfg, s, estimator=MockPoseEstimator([]), player=MockPlayer(), sinks=[MockSink()],
                       speak=lambda _: None, clock=lambda: clock["t"])  # fmt: skip


def run(m, clock, fps: float, seconds: float) -> None:
    for _ in range(int(fps * seconds)):
        clock["t"] += 1.0 / fps
        m.process(None, clock["t"], [])


def test_object_scan_pauses_while_the_fall_lane_is_slow(cfg, scfg):
    clock = {"t": 0.0}
    m = monitor(cfg, scfg, clock)
    try:
        assert not m._scan_gate()  # not yet 10 s of fall-lane history: no scan
        run(m, clock, 6, 11)
        assert m._scan_gate()
        run(m, clock, 4.5, 10)
        assert m._scan_gate()  # between 4 and 5: stays as it is
        run(m, clock, 3, 10)
        assert not m._scan_gate()
        run(m, clock, 4.5, 10)
        assert not m._scan_gate()  # resumes only at >= 5
        run(m, clock, 6, 10)
        assert m._scan_gate()
    finally:
        m.close()


def test_live_boxes_are_fresh_and_feed_the_behaviour_layer(cfg, scfg):
    clock = {"t": 100.0}
    m = monitor(cfg, scfg, clock)
    try:
        phone = SeenObject("cell phone", 0.8, BBox(10, 40, 60, 120), 0.0)
        m._scan_result(5.0, [phone])
        assert [o.label for o in m.live_boxes()] == ["cell phone"] and not m.live_boxes()[0].sure  # "possibly"
        assert any(o.label == "cell phone" for o in m.behaviour.objects)
        clock["t"] += 2.5 * m.scfg.behaviour.scan_interval_s + 0.1  # older than 2.5 scan periods
        assert m.live_boxes() == []
        m._scan_result(6.0, [phone])
        m.scfg = m.scfg.updated({"behaviour": {"show_boxes": False}})
        assert m.live_boxes() == []
    finally:
        m.close()


def test_scanner_uses_the_gate_and_reports_its_objects(cfg, scfg):
    seen: list = []
    allowed = {"v": False}
    cup = SeenObject("cup", 0.7, BBox(0, 0, 10, 10), 0.0)
    sc = ObjectScanner(cfg, scfg.behaviour, lambda: allowed["v"], lambda t, o: seen.append(o), detect=lambda img: [cup])
    img = np.zeros((48, 64, 3), np.uint8)
    sc.start()
    try:
        sc.submit(img, 1.0)
        import time

        time.sleep(0.3)
        assert seen == []  # gate closed: nothing detected
        allowed["v"] = True
        sc.submit(img, 2.0)
        deadline = time.monotonic() + 3
        while not seen and time.monotonic() < deadline:
            time.sleep(0.02)
        assert seen and seen[0][0].label == "cup"
    finally:
        sc.stop()


def _teal(img: np.ndarray) -> np.ndarray:
    return np.all(img == np.array(OBJECT, np.uint8), axis=2)


def test_live_view_draws_labelled_boxes_most_confident_first():
    img = np.zeros((240, 320, 3), np.uint8)
    objs = [
        SeenObject("cup", 0.9, BBox(20, 60, 80, 120), 0.0),
        SeenObject("book", 0.3, BBox(200, 150, 300, 230), 0.0),
    ]
    out = draw_live(img, [], {"state": "MONITORING"}, objs, max_labels=1)
    assert _teal(out[60:121, 20:81]).any()  # the confident cup is drawn
    assert not _teal(out[150:231, 200:301]).any()  # the cap leaves the weak one out
    assert _teal(draw_live(img, [], {}, objs, 5)[150:231, 200:301]).any()


def test_analysed_video_shows_the_skeleton_and_caps_the_boxes(cfg):
    ov = Overlay(cfg.overlay.model_copy(update={"side_panel": False, "max_object_labels": 1}))
    pose = np.array([[100 + 5 * i, 50 + 10 * i, 0.9] for i in range(17)], float)
    person = PersonState(1, BBox(80, 40, 200, 230), pose=pose)
    objs = [Track(1, "cup", BBox(220, 20, 260, 60), conf=0.9), Track(2, "book", BBox(260, 150, 310, 200), conf=0.4)]
    ctx = FrameContext(0, 0.0, (320, 240), persons=[person], objects=objs)
    frame = np.zeros((240, 320, 3), np.uint8)
    out = ov.draw(frame, ctx)
    assert out.shape == frame.shape
    green = np.all(out == np.array((80, 200, 80), np.uint8), axis=2)
    assert green[50:220, 100:190].any()  # skeleton drawn
    assert out[20:61, 220:261].any() and not out[150:201, 260:311].any()  # one box (the cap), the confident one


@pytest.mark.slow
def test_real_live_scan_covers_every_coco_class_but_person(cfg, scfg):
    sc = ObjectScanner(cfg, scfg.behaviour, lambda: True, lambda t, o: None)
    sc.detect(np.zeros((240, 320, 3), np.uint8))  # loads yolov8n
    names = sc._model.names
    assert len(names) == 80 and len(sc._classes) == 79 and "person" not in {names[i] for i in sc._classes}

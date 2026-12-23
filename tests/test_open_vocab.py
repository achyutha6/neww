"""Step 10 (addition A): the optional YOLO-World live scan: off by default, its own slower rate and
class list, boxes merged with the COCO scan, and a missing model reported without touching the fall lane."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from hbu.alerts import MockPlayer, MockSink
from hbu.live.behaviour import ObjectScanner, SeenObject
from hbu.live.camera import FakeCamera
from hbu.live.monitor import LiveMonitor
from hbu.perception.open_vocab import OpenVocabDetector, merge_objects
from hbu.pose.estimator import MockPoseEstimator
from hbu.safety.config import load_safety_config
from hbu.schemas import BBox


def make(cfg, tmp_path, clock=None, **behaviour):
    s = load_safety_config(cfg.path(cfg.safety_file)).updated(
        {"alerts": {"dir": str(tmp_path / "alerts")}, "behaviour": behaviour}
    )
    kw = {"clock": clock} if clock else {}
    return LiveMonitor(cfg, s, estimator=MockPoseEstimator([]), player=MockPlayer(), sinks=[MockSink()],
                       speak=lambda _: None, **kw)  # fmt: skip


def test_on_by_default_with_the_bundled_yoloe_model(cfg, tmp_path):
    m = make(cfg, tmp_path)
    ov = cfg.detector.open_vocab
    assert m.scfg.behaviour.open_vocab_scan and ov.live_model == "yoloe-11s-seg-pf.pt"
    assert {"person", "hand", "wall"} <= set(ov.live_ignore)  # the pose draws people; no room tags
    m.close()
    off = make(cfg, tmp_path, open_vocab_scan=False)
    off.start(FakeCamera([], live=True))
    try:
        assert off._ov_scanner is None and not off.behaviour_status()["open_vocab_scan"]["running"]
    finally:
        off.close()


def test_switched_on_it_runs_slower_and_stops_with_the_monitor(cfg, tmp_path):
    m = make(cfg, tmp_path, open_vocab_scan=True)
    m.start(FakeCamera([], live=True))
    try:
        ov = m._ov_scanner
        assert ov is not None and ov.open_vocab and ov.interval_s == 4.0 > m._scanner.interval_s
        assert m.behaviour_status()["open_vocab_scan"]["running"]
    finally:
        m.stop()
    assert m._ov_scanner is None
    m.close()


def test_its_boxes_join_the_live_view_while_fresh(cfg, tmp_path):
    clock = {"t": 50.0}
    m = make(cfg, tmp_path, clock=lambda: clock["t"], open_vocab_scan=True)
    keys = SeenObject("keys", 0.4, BBox(5, 5, 20, 20), 0.0)
    cup = SeenObject("cup", 0.8, BBox(30, 30, 60, 60), 0.0)
    m._scan_result(1.0, [cup])
    m._extra_result(1.0, [keys])
    assert {o.label for o in m.live_boxes()} == {"cup", "keys"}
    clock["t"] += 8  # COCO boxes (3 s scan) are stale, extra-object boxes (4 s scan) still fresh
    assert [o.label for o in m.live_boxes()] == ["keys"]
    assert any(o.label == "keys" for o in m.behaviour.objects)
    m.close()


def test_a_missing_model_is_reported_not_raised(cfg, tmp_path):
    s = load_safety_config(cfg.path(cfg.safety_file))

    def broken(img):
        raise ModuleNotFoundError("clip")

    sc = ObjectScanner(cfg, s.behaviour, lambda: True, lambda t, o: None, detect=broken, open_vocab=True)
    sc.start()
    try:
        sc.submit(np.zeros((32, 32, 3), np.uint8), 0.0)
        deadline = time.monotonic() + 3
        while sc.error is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert sc.error and "YOLO-World" in sc.error
    finally:
        sc.stop()


def test_merge_drops_double_boxes():
    cup = SeenObject("cup", 0.8, BBox(0, 0, 40, 40), 0.0)
    mug = SeenObject("mug", 0.5, BBox(2, 1, 41, 40), 0.0)  # the same thing seen by the extra model
    pen = SeenObject("pen", 0.6, BBox(100, 100, 110, 160), 0.0)
    assert [o.label for o in merge_objects([cup], [mug, pen])] == ["cup", "pen"]


def test_extra_detector_leaves_out_body_and_room_tags(cfg):
    import torch

    class Boxes:
        xyxy = torch.tensor([[10.0, 10, 20, 60], [0, 0, 300, 400], [50, 50, 90, 70], [0, 0, 200, 300], [5, 5, 9, 9]])
        cls = torch.tensor([0.0, 1, 2, 3, 4])
        conf = torch.tensor([0.7, 0.9, 0.5, 0.6, 0.4])

    class Result:  # labels seen as false on the test webcam: a person role and a rare object
        boxes, names = Boxes(), {0: "pen", 1: "person", 2: "iphone", 3: "college student", 4: "harpsichord"}

    det = OpenVocabDetector(cfg)
    det._model = type("M", (), {"predict": lambda self, *a, **k: [Result()]})()
    assert det.prompt_free and det.available()  # the weights are bundled in models/
    assert [o.label for o in det.detect(np.zeros((8, 8, 3), np.uint8))] == ["pen", "phone"]  # household only


@pytest.mark.slow
def test_real_yoloe_finds_objects_offline(cfg):
    import cv2
    import ultralytics

    img = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    det = OpenVocabDetector(cfg, conf=0.1)
    labels = {o.label for o in det.detect(img)}
    allowed = det.allow | set(det.synonyms.values())
    assert labels <= allowed and "person" not in labels and "bus" not in labels  # household names only


def test_large_boxes_on_the_person_are_dropped_small_held_things_stay():
    from hbu.perception.open_vocab import off_person
    from hbu.schemas import PersonState

    p = PersonState(1, BBox(100, 50, 300, 450))
    jacket = SeenObject("jacket", 0.6, BBox(110, 150, 290, 300), 0.0)  # large and on the person
    phone = SeenObject("phone", 0.6, BBox(200, 200, 230, 250), 0.0)  # small, in the hand
    chair = SeenObject("chair", 0.6, BBox(280, 250, 420, 450), 0.0)  # beside the person
    assert [o.label for o in off_person([jacket, phone, chair], [p])] == ["phone", "chair"]


def test_things_worn_on_the_head_are_not_objects_around():
    from hbu.perception.open_vocab import off_person
    from hbu.schemas import PersonState

    p = PersonState(1, BBox(100, 50, 300, 450))
    on_face = SeenObject("glasses", 0.8, BBox(170, 90, 230, 110), 0.0)
    on_table = SeenObject("glasses", 0.6, BBox(400, 300, 440, 320), 0.0)
    assert off_person([on_face, on_table], [p]) == [on_table]

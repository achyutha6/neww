"""Step 10 (addition A): the optional YOLO-World live scan: off by default, its own slower rate and
class list, boxes merged with the COCO scan, and a missing model reported without touching the fall lane."""

from __future__ import annotations

import time

import numpy as np

from hbu.alerts import MockPlayer, MockSink
from hbu.live.behaviour import ObjectScanner, SeenObject
from hbu.live.camera import FakeCamera
from hbu.live.monitor import LiveMonitor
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


def test_off_by_default_and_lists_objects_coco_lacks(cfg, tmp_path):
    m = make(cfg, tmp_path)
    assert not m.scfg.behaviour.open_vocab_scan and not cfg.detector.open_vocab.enabled
    assert {"keys", "wallet", "cutting board", "pan", "pot"} <= set(cfg.detector.open_vocab.live_classes)
    m.start(FakeCamera([], live=True))
    try:
        assert m._ov_scanner is None and not m.behaviour_status()["open_vocab_scan"]["running"]
    finally:
        m.close()


def test_switched_on_it_runs_slower_and_stops_with_the_monitor(cfg, tmp_path):
    m = make(cfg, tmp_path, open_vocab_scan=True)
    m.start(FakeCamera([], live=True))
    try:
        ov = m._ov_scanner
        assert ov is not None and ov.open_vocab and ov.interval_s == 6.0 > m._scanner.interval_s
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
    clock["t"] += 10  # COCO boxes (3 s scan) are stale, YOLO-World boxes (6 s scan) still fresh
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

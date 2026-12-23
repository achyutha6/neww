"""The slow scene scan: the larger detector looks at the whole room about every 10 s (books on shelves,
chairs, bags), behind the fall gate; its objects join the live view; stricter thresholds for confused labels."""

from __future__ import annotations

import numpy as np

from hbu.alerts import MockPlayer, MockSink
from hbu.live.behaviour import ObjectScanner, SeenObject
from hbu.live.camera import FakeCamera
from hbu.live.monitor import LiveMonitor
from hbu.pose.estimator import MockPoseEstimator
from hbu.safety.config import load_safety_config
from hbu.schemas import BBox, PersonState


def make(cfg, tmp_path, clock=None, **behaviour):
    s = load_safety_config(cfg.path(cfg.safety_file)).updated(
        {"alerts": {"dir": str(tmp_path / "a")}, "behaviour": behaviour}
    )
    kw = {"clock": clock} if clock else {}
    return LiveMonitor(cfg, s, estimator=MockPoseEstimator([]), player=MockPlayer(), sinks=[MockSink()],
                       speak=lambda _: None, **kw)  # fmt: skip


def test_scene_scan_runs_slowly_with_the_larger_detector(cfg, tmp_path):
    assert not make(cfg, tmp_path).scfg.behaviour.scene_scan  # off until the webcam speed test
    m = make(cfg, tmp_path, scene_scan=True)
    assert m.scfg.behaviour.scene_scan_interval_s == 10
    m.start(FakeCamera([], live=True))
    try:
        sc = m._scene_scanner
        assert sc is not None and sc.scene and sc.interval_s == 10 and m.behaviour_status()["scene_scan"]["running"]
    finally:
        m.stop()
    assert m._scene_scanner is None
    m.close()
    off = make(cfg, tmp_path)
    off.start(FakeCamera([], live=True))
    assert off._scene_scanner is None
    off.close()


def test_scene_objects_join_the_live_view_and_become_visible(cfg, tmp_path):
    clock = {"t": 50.0}
    m = make(cfg, tmp_path, clock=lambda: clock["t"])
    m.persons = [PersonState(1, BBox(200, 100, 300, 400))]
    m.person_actions = {1: "sitting"}
    shelf_books = [SeenObject("book", 0.5, BBox(20, 60, 60, 120), 0.0),
                   SeenObject("backpack", 0.6, BBox(70, 40, 140, 120), 0.0)]
    m._scene_result(1.0, shelf_books)
    assert {o.label for o in m.live_boxes()} == {"book", "backpack"} and m.status()["possibly"] == ["backpack", "book"]
    clock["t"] += 10
    m._scene_result(2.0, shelf_books)  # seen in 2 scene scans: "visible"
    st = m.status()
    assert st["possibly"] == [] and {"book", "backpack"} <= {i["label"] for i in st["around"]}
    clock["t"] += 30  # older than 2.5 scene periods: gone
    assert m.live_boxes() == []
    m.close()


def test_scans_drop_often_confused_labels_below_their_threshold(cfg, tmp_path):
    import torch

    class Boxes:
        xyxy = torch.tensor([[10.0, 10, 50, 50], [60, 60, 90, 90]])
        cls = torch.tensor([0.0, 1])
        conf = torch.tensor([0.35, 0.35])

    class Result:
        boxes, names = Boxes(), {0: "scissors", 1: "book"}

    s = load_safety_config(cfg.path(cfg.safety_file))
    sc = ObjectScanner(cfg, s.behaviour, lambda: True, lambda t, o: None, scene=True)
    sc._model = type("M", (), {"predict": lambda self, *a, **k: [Result()]})()
    sc._classes = None
    assert [o.label for o in sc.detect(np.zeros((8, 8, 3), np.uint8))] == ["book"]  # scissors needs 0.5

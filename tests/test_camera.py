"""Webcam opening: backend fallback (DSHOW, MSMF, default), warm-up frames, usable-frame check."""

from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

from hbu.live.camera import CameraSource, backend_order

WHITE = np.full((48, 64, 3), 249, np.uint8)
ROOM = np.random.default_rng(0).integers(40, 200, (48, 64, 3), dtype=np.uint8)


class FakeCapture:
    """Stands in for cv2.VideoCapture: ``frames`` are returned in order (None = a failed read),
    then ``tail`` forever (None = no frames at all)."""

    def __init__(self, opens: bool = True, frames: list | None = None, tail: np.ndarray | None = None) -> None:
        self.opens, self.frames, self.tail = opens, list(frames or []), tail
        self.released = False
        self.props: dict[int, float] = {}

    def isOpened(self) -> bool:  # noqa: N802 (OpenCV's name)
        return self.opens and not self.released

    def set(self, prop: int, value: float) -> bool:
        self.props[prop] = value
        return True

    def read(self):
        if self.frames:
            f = self.frames.pop(0)
            return (f is not None), f
        return (self.tail is not None), self.tail

    def release(self) -> None:
        self.released = True


def opener(caps: dict[int, FakeCapture], calls: list[int]):
    def open_(index: int, api: int) -> FakeCapture:
        calls.append(api)
        return caps.get(api, FakeCapture(opens=False))

    return open_


def test_backend_order():
    assert backend_order("dshow", windows=True) == ["dshow", "msmf", "any"]
    assert backend_order("MSMF", windows=True) == ["msmf", "dshow", "any"]
    assert backend_order("strange", windows=True) == ["dshow", "msmf", "any"]
    assert backend_order("dshow", windows=False) == ["any"]


def test_dshow_with_warm_up_frames_is_used_and_the_first_good_frame_kept():
    cap = FakeCapture(frames=[WHITE, None, WHITE, WHITE, WHITE, WHITE, ROOM], tail=ROOM)
    calls: list[int] = []
    cam = CameraSource(0, "dshow", warmup_frames=5, opener=opener({cv2.CAP_DSHOW: cap}, calls), windows=True)
    assert cam.open() and cam.backend_used == "dshow" and calls == [cv2.CAP_DSHOW]
    ok, img, _ = cam.read()
    assert ok and img is ROOM  # five warm-up frames (and one failed read) skipped; the good frame not wasted
    assert cap.props[cv2.CAP_PROP_FRAME_WIDTH] == 640 and cap.props[cv2.CAP_PROP_BUFFERSIZE] == 1
    cam.release()
    assert cap.released and cam.read()[0] is False


def test_falls_back_to_msmf_then_default():
    dead = FakeCapture(opens=True, tail=None)  # opens, but never delivers a frame
    msmf = FakeCapture(tail=ROOM)
    calls: list[int] = []
    cam = CameraSource(0, "dshow", warmup_frames=2, opener=opener({cv2.CAP_DSHOW: dead, cv2.CAP_MSMF: msmf}, calls),
                       windows=True)  # fmt: skip
    assert cam.open() and cam.backend_used == "msmf" and dead.released
    assert calls == [cv2.CAP_DSHOW, cv2.CAP_MSMF]
    calls.clear()
    anyb = FakeCapture(tail=ROOM)
    cam = CameraSource(0, "dshow", warmup_frames=0, opener=opener({cv2.CAP_ANY: anyb}, calls), windows=True)
    assert cam.open() and cam.backend_used == "any" and calls == [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]


def test_no_backend_works_reports_why():
    dead = FakeCapture(opens=True, tail=None)
    cam = CameraSource(0, "dshow", warmup_frames=1, opener=opener({cv2.CAP_DSHOW: dead}, []), windows=True)
    assert not cam.open() and cam.backend_used is None and dead.released
    assert cam.last_error == "dshow: opens but delivers no frame; msmf: does not open; any: does not open"


def test_live_status_shows_the_backend(cfg, tmp_path):
    from hbu.alerts import MockPlayer, MockSink
    from hbu.live.monitor import LiveMonitor
    from hbu.pose.estimator import MockPoseEstimator
    from hbu.safety.config import safety_config

    scfg = safety_config(cfg).updated(
        {"alerts": {"dir": str(tmp_path / "alerts")}, "actions": {"mode": "rules"}, "tasks": {"analysis": False}}
    )  # a CameraSource counts as a real webcam: no analysis models in this test
    m = LiveMonitor(cfg, scfg, estimator=MockPoseEstimator([]), player=MockPlayer(), sinks=[MockSink()],
                    speak=lambda _: None)  # fmt: skip
    caps = {cv2.CAP_DSHOW: FakeCapture(opens=False), cv2.CAP_MSMF: FakeCapture(tail=ROOM)}
    cam = CameraSource(0, "dshow", warmup_frames=3, opener=opener(caps, []), windows=True)
    try:
        m.start(cam)
        deadline = time.monotonic() + 5
        while m.status()["camera"] != "ok" and time.monotonic() < deadline:
            time.sleep(0.02)
        s = m.status()
        assert s["camera"] == "ok" and s["camera_backend"] == "msmf" and s["camera_error"] is None
    finally:
        m.close()


@pytest.mark.parametrize("warmup", [0, 5])
def test_warm_up_is_a_setting(cfg, warmup):
    from hbu.live.monitor import make_source
    from hbu.safety.config import safety_config

    src = make_source("0", safety_config(cfg).updated({"live": {"camera_warmup_frames": warmup}}))
    assert isinstance(src, CameraSource) and src.warmup_frames == warmup

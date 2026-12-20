"""Frame sources and the capture thread (latest frame only, auto-reconnect).

* :class:`CameraSource`: a webcam (Windows: DirectShow, Media Foundation, then the default;
  warm-up frames discarded), timestamps = the real clock.
* :class:`VideoFileSource`: a file; timestamps = video time, paced by an optionally
  accelerated clock (``time_scale``; for tests only, always logged).
* :class:`SkeletonSource`: SYNTHETIC stick figures with their keypoints (no pose model).
* :class:`FakeCamera`: scripted frames for tests (``None`` = a failed read).

For a webcam the capture thread keeps only the newest frame: when processing is slow
the older frames are dropped (load shedding) and counted.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Frame:
    image: np.ndarray
    t: float  # monitor time (seconds)
    index: int
    meta: dict[str, Any] = field(default_factory=dict)  # SYNTHETIC sources: {"persons": [...]}


class FrameSource(ABC):
    live = True  # True: webcam (drop old frames); False: file (video time, no real-time loss)
    check_quality = True
    fps = 15.0
    name = "source"

    @abstractmethod
    def open(self) -> bool: ...

    @abstractmethod
    def read(self) -> tuple[bool, np.ndarray | None, dict[str, Any]]:
        """(ok, frame, meta); ``ok`` False = failure (webcam) or end of file."""

    def release(self) -> None:
        return None


BACKENDS = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}


def backend_order(preferred: str, windows: bool | None = None) -> list[str]:
    """Backends to try, preferred first. Windows: DirectShow, Media Foundation, then OpenCV's
    default (some laptop webcams open with only one of them); elsewhere the default only."""
    windows = sys.platform == "win32" if windows is None else windows
    if not windows:
        return ["any"]
    order = ["dshow", "msmf", "any"]
    p = preferred.lower()
    return [p, *(b for b in order if b != p)] if p in order else order


class CameraSource(FrameSource):
    """A webcam. ``open`` tries the backends in :func:`backend_order`, discards
    ``warmup_frames`` frames (the first frames of many webcams are white or black while the
    exposure settles) and accepts a backend only after it delivered a usable frame."""

    def __init__(
        self,
        index: int = 0,
        backend: str = "dshow",
        width: int = 640,
        height: int = 480,
        warmup_frames: int = 5,
        opener: Callable[[int, int], Any] | None = None,
        windows: bool | None = None,
    ) -> None:
        self.index, self.backend, self.width, self.height = index, backend, width, height
        self.warmup_frames = max(0, int(warmup_frames))
        self.opener = opener or cv2.VideoCapture  # tests pass a fake capture
        self.order = backend_order(backend, windows)
        self.name = f"camera {index}"
        self.cap: Any = None
        self.backend_used: str | None = None  # the backend that delivered frames (shown in the status)
        self.last_error: str | None = None
        self._first: np.ndarray | None = None

    def open(self) -> bool:
        self.release()
        tried = []
        for name in self.order:
            cap = self.opener(self.index, BACKENDS[name])
            if not cap.isOpened():
                cap.release()
                tried.append(f"{name}: does not open")
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            frame = self._first_usable(cap)
            if frame is None:
                cap.release()
                tried.append(f"{name}: opens but delivers no frame")
                continue
            self.cap, self._first, self.backend_used, self.last_error = cap, frame, name, None
            log.info("Camera %d opened with %s (%d warm-up frames discarded)", self.index, name.upper(),
                     self.warmup_frames)  # fmt: skip
            return True
        self.last_error = "; ".join(tried)
        log.warning("Camera %d: no backend works (%s)", self.index, self.last_error)
        return False

    def _first_usable(self, cap: Any) -> np.ndarray | None:
        """Discard the warm-up frames, then return the next usable frame (a few failed reads are
        allowed while the camera starts); None if the camera delivers nothing."""
        discarded = 0
        for _ in range(self.warmup_frames + 10):
            ok, img = cap.read()
            if not ok or img is None or img.size == 0:
                continue
            if discarded < self.warmup_frames:
                discarded += 1
                continue
            return img
        return None

    def read(self) -> tuple[bool, np.ndarray | None, dict[str, Any]]:
        if self.cap is None:
            return False, None, {}
        if self._first is not None:  # the frame that proved the camera works is not wasted
            img, self._first = self._first, None
            return True, img, {}
        ok, img = self.cap.read()
        return bool(ok) and img is not None, img, {}

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self._first = None


class VideoFileSource(FrameSource):
    live = False

    def __init__(self, path: str | Path, loop: bool = False) -> None:
        self.path = Path(path)
        self.loop = loop  # start again at the end (benchmarks); video time keeps increasing
        self.name = f"video {self.path.name}" + (" (looped)" if loop else "")
        self.cap: cv2.VideoCapture | None = None

    def open(self) -> bool:
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            return False
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and 1.0 <= fps <= 240.0 else 15.0
        return True

    def read(self) -> tuple[bool, np.ndarray | None, dict[str, Any]]:
        if self.cap is None:
            return False, None, {}
        ok, img = self.cap.read()
        if not ok and self.loop:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, img = self.cap.read()
        return bool(ok) and img is not None, img, {}

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class SkeletonSource(FrameSource):
    """SYNTHETIC: a scripted skeleton scenario drawn as a stick figure; keypoints in ``meta``."""

    live = False
    check_quality = False

    def __init__(self, scenario: str, fps: float = 10.0, seed: int = 0) -> None:
        """`scenario`: a scripted scenario name or a sample file `data/samples/falls/*.json`."""
        if scenario.endswith(".json"):
            from hbu.safety.fall_eval import load_sample_frames

            data, self.frames = load_sample_frames(scenario)
            fps = float(data["fps"])
            scenario = data["name"]
        else:
            from hbu.synthetic.skeleton import scenario as make

            self.frames = make(scenario, fps, seed)
        self.fps = fps
        self.name = f"SYNTHETIC skeleton '{scenario}'"
        self._i = 0

    def open(self) -> bool:
        self._i = 0
        return True

    def read(self) -> tuple[bool, np.ndarray | None, dict[str, Any]]:
        from hbu.pose.keypoints import SKELETON_EDGES
        from hbu.schemas import PersonState
        from hbu.synthetic.skeleton import HEIGHT, WIDTH

        if self._i >= len(self.frames):
            return False, None, {}
        f = self.frames[self._i]
        self._i += 1
        img = np.full((HEIGHT, WIDTH, 3), 60, np.uint8)
        cv2.putText(img, "SYNTHETIC", (10, HEIGHT - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        persons = []
        if f.keypoints is not None:
            k = f.keypoints
            for a, b in SKELETON_EDGES:
                if k[a, 2] > 0 and k[b, 2] > 0:
                    cv2.line(img, (int(k[a, 0]), int(k[a, 1])), (int(k[b, 0]), int(k[b, 1])), (230, 230, 230), 6)
            persons = [PersonState(1, f.bbox, pose=k)]
        return True, img, {"persons": persons}


class FakeCamera(FrameSource):
    """Tests: returns the given frames in order; ``None`` = a failed read (a webcam then
    reconnects and continues with the next frame). ``open_failures`` makes the first N opens fail."""

    def __init__(
        self, frames: list[np.ndarray | None], live: bool = True, open_failures: int = 0, fps: float = 15.0
    ) -> None:
        self.frames = list(frames)
        self.live = live
        self.open_failures = open_failures
        self.fps = fps
        self.opens = 0
        self.name = "fake camera"
        self._i = 0

    def open(self) -> bool:
        self.opens += 1
        return self.opens > self.open_failures

    def read(self) -> tuple[bool, np.ndarray | None, dict[str, Any]]:
        if self._i >= len(self.frames):
            if self.live:
                time.sleep(0.01)
                return False, None, {}
            return False, None, {}
        img = self.frames[self._i]
        self._i += 1
        return img is not None, img, {}


def frame_quality(img: np.ndarray, dark_mean: float, blocked_std: float) -> str | None:
    """A warning when the image is unusable for pose estimation, else None."""
    small = cv2.resize(img, (64, 48), interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    mean, std = float(grey.mean()), float(grey.std())
    if std < blocked_std:
        return "camera blocked or covered (or the room is completely dark)"
    if mean < dark_mean:
        return "too dark: please turn on a light"
    return None


class LatestFrame:
    """A one-frame slot. Webcam: a new frame replaces an unread one (counted as dropped).
    File: ``put`` waits until the previous frame was taken (no frame is lost)."""

    def __init__(self) -> None:
        self._frame: Frame | None = None
        self._cond = threading.Condition()
        self.dropped = 0

    def put(self, frame: Frame, wait: bool = False, stop: threading.Event | None = None) -> None:
        with self._cond:
            while wait and self._frame is not None and not (stop and stop.is_set()):
                self._cond.wait(timeout=0.1)
            if self._frame is not None:
                self.dropped += 1
            self._frame = frame
            self._cond.notify_all()

    def get(self, timeout: float = 0.2) -> Frame | None:
        with self._cond:
            if self._frame is None:
                self._cond.wait(timeout=timeout)
            frame, self._frame = self._frame, None
            self._cond.notify_all()
            return frame


class CaptureThread:
    """Reads frames into a :class:`LatestFrame`; reconnects a webcam with backoff."""

    def __init__(
        self,
        source: FrameSource,
        slot: LatestFrame,
        clock: Callable[[], float],
        reconnect_min_s: float = 1.0,
        reconnect_max_s: float = 10.0,
        max_fps: float = 0.0,
        time_scale: float = 1.0,
    ) -> None:
        self.source, self.slot, self.clock = source, slot, clock
        self.reconnect_min_s, self.reconnect_max_s = reconnect_min_s, reconnect_max_s
        self.max_fps = max_fps
        self.time_scale = time_scale
        self.state = "starting"  # starting | ok | reconnecting | ended | stopped
        self.reconnects = 0
        self.frames = 0
        self.ended = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="capture", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self.source.release()
        self.state = "stopped"

    def _connect(self) -> bool:
        delay = self.reconnect_min_s
        while not self._stop.is_set():
            if self.source.open():
                self.state = "ok"
                return True
            self.state = "reconnecting"
            log.warning("Cannot open %s; retrying in %.0f s", self.source.name, delay)
            self._stop.wait(delay)
            delay = min(self.reconnect_max_s, delay * 2)
        return False

    def _run(self) -> None:
        if not self._connect():
            return
        if self.source.live:
            self._run_live()
        else:
            self._run_file()

    def _run_live(self) -> None:
        idx = 0
        while not self._stop.is_set():
            ok, img, meta = self.source.read()
            if not ok:
                self.reconnects += 1
                self.state = "reconnecting"
                log.warning("%s stopped delivering frames; reconnecting", self.source.name)
                self.source.release()
                if not self._connect():
                    return
                continue
            self.slot.put(Frame(img, self.clock(), idx, meta))  # type: ignore[arg-type]
            idx += 1
            self.frames += 1

    def _run_file(self) -> None:
        """Every frame in order (subsampled to ``max_fps``), paced so video time follows
        the (possibly accelerated) clock; frame timestamps are the video time."""
        step = max(1, int(round(self.source.fps / self.max_fps))) if self.max_fps else 1
        start = self.clock()
        idx = 0
        while not self._stop.is_set():
            ok, img, meta = self.source.read()
            if not ok:
                break
            t = idx / self.source.fps
            if idx % step == 0:
                while not self._stop.is_set() and (self.clock() - start) * self.time_scale < t:
                    self._stop.wait(0.005)
                self.slot.put(Frame(img, t, idx, meta), wait=True, stop=self._stop)  # type: ignore[arg-type]
                self.frames += 1
            idx += 1
        self.state = "ended"
        self.ended.set()

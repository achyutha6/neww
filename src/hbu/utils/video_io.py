"""Video input/output helpers.

``iter_frames`` yields frames from a video file, a webcam index or an image
folder, resampled to a target fps and resized. ``VideoWriter`` writes a
browser-playable H.264 MP4 through imageio-ffmpeg when available and falls
back to OpenCV's ``mp4v`` codec otherwise.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass
class FramePacket:
    frame: np.ndarray  # BGR image
    frame_idx: int  # index in the processed (resampled) stream
    source_idx: int  # index in the original source
    timestamp: float  # seconds since start


@dataclass
class SourceInfo:
    fps: float
    frame_count: int  # -1 when unknown (webcam)
    width: int
    height: int


def resize_keep_aspect(frame: np.ndarray, width: int) -> np.ndarray:
    if width <= 0 or frame.shape[1] == width:
        return frame
    h = int(round(frame.shape[0] * width / frame.shape[1]))
    return cv2.resize(frame, (width, h), interpolation=cv2.INTER_AREA)


def _is_webcam(source: str | int) -> bool:
    return isinstance(source, int) or (isinstance(source, str) and source.isdigit())


def _valid_fps(value: float | None) -> float:
    """OpenCV reports unknown rates as 0, -1 or nonsense (webcams); return 0.0 for those."""
    try:
        fps = float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return fps if 0.0 < fps < 1000.0 else 0.0


def probe(source: str | int) -> SourceInfo:
    """Return fps/size/frame-count for a source without reading it fully."""
    path = Path(str(source))
    if not _is_webcam(source) and path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        if not files:
            raise FileNotFoundError(f"No images in folder {path}")
        img = cv2.imread(str(files[0]))
        return SourceInfo(fps=0.0, frame_count=len(files), width=img.shape[1], height=img.shape[0])
    cap = cv2.VideoCapture(int(source) if _is_webcam(source) else str(source))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video source: {source}")
    info = SourceInfo(
        fps=_valid_fps(cap.get(cv2.CAP_PROP_FPS)),
        frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or -1) if not _is_webcam(source) else -1,
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    cap.release()
    return info


def iter_frames(
    source: str | int,
    fps_target: float = 0.0,
    resize_width: int = 0,
    max_frames: int = 0,
    folder_fps: float = 15.0,
) -> Iterator[FramePacket]:
    """Yield frames resampled to ``fps_target`` (0 = keep source rate)."""
    path = Path(str(source))
    if not _is_webcam(source) and path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        out_idx = 0
        for i, f in enumerate(files):
            img = cv2.imread(str(f))
            if img is None:
                log.warning("Skipping unreadable image %s", f)
                continue
            yield FramePacket(resize_keep_aspect(img, resize_width), out_idx, i, i / folder_fps)
            out_idx += 1
            if max_frames and out_idx >= max_frames:
                return
        return

    live = _is_webcam(source)
    cap = cv2.VideoCapture(int(source) if live else str(source))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video source: {source}")
    if live:
        yield from _iter_live(cap, fps_target, resize_width, max_frames)
        return
    src_fps = _valid_fps(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    step = src_fps / fps_target if fps_target and fps_target < src_fps else 1.0
    next_keep = 0.0
    src_idx = 0
    out_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if src_idx + 1e-6 >= next_keep:
                next_keep += step
                yield FramePacket(resize_keep_aspect(frame, resize_width), out_idx, src_idx, src_idx / src_fps)
                out_idx += 1
                if max_frames and out_idx >= max_frames:
                    break
            src_idx += 1
    finally:
        cap.release()


def _iter_live(cap: cv2.VideoCapture, fps_target: float, resize_width: int, max_frames: int) -> Iterator[FramePacket]:
    """Live camera: wall-clock timestamps, and frames kept at most ``fps_target`` times per second.

    A camera delivers frames as fast as they are read (its nominal rate is often unknown), so
    resampling by frame count would give wrong times when processing is slower than the camera.
    """
    t0 = time.monotonic()
    min_gap = 1.0 / fps_target if fps_target and fps_target > 0 else 0.0
    last_kept = -float("inf")
    src_idx = out_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            now = time.monotonic() - t0
            if now - last_kept + 1e-6 >= min_gap:
                last_kept = now
                yield FramePacket(resize_keep_aspect(frame, resize_width), out_idx, src_idx, now)
                out_idx += 1
                if max_frames and out_idx >= max_frames:
                    break
            src_idx += 1
    finally:
        cap.release()


class VideoWriter:
    """Write BGR frames to MP4, preferring browser-playable H.264."""

    def __init__(self, path: str | Path, fps: float, prefer_h264: bool = True) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps) if fps and fps > 0 else 15.0
        self.prefer_h264 = prefer_h264
        self._writer = None
        self._cv_writer: cv2.VideoWriter | None = None
        self.codec = ""
        self.frames_written = 0
        self._size: tuple[int, int] | None = None

    def _open(self, width: int, height: int) -> None:
        self._size = (width, height)
        if self.prefer_h264:
            try:
                import imageio.v2 as imageio

                self._writer = imageio.get_writer(
                    str(self.path),
                    fps=self.fps,
                    codec="libx264",
                    quality=7,
                    pixelformat="yuv420p",
                    macro_block_size=2,
                    ffmpeg_log_level="error",
                )
                self.codec = "h264"
                return
            except Exception as exc:  # imageio-ffmpeg missing or no libx264
                log.info("H.264 writer unavailable (%s); falling back to OpenCV mp4v", exc)
                self._writer = None
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._cv_writer = cv2.VideoWriter(str(self.path), fourcc, self.fps, (width, height))
        if not self._cv_writer.isOpened():
            raise RuntimeError(f"Cannot open video writer for {self.path}")
        self.codec = "mp4v"

    def write(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        if self._size is None:
            self._open(w, h)
        elif (w, h) != self._size:
            frame = cv2.resize(frame, self._size)
        if self._writer is not None:
            self._writer.append_data(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        elif self._cv_writer is not None:
            self._cv_writer.write(frame)
        self.frames_written += 1

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None

    def __enter__(self) -> VideoWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

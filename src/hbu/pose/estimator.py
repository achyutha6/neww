"""Body-keypoint estimators behind one interface: YOLOv8-pose (ultralytics) and a mock.

``estimate(frame)`` returns the people in the frame with COCO-17 keypoints in
``PersonState.pose`` ((17, 3): x, y, confidence). ``attach(frame, persons)`` adds keypoints
to persons that another detector already found (matched by box IoU).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from hbu.pose.keypoints import keypoint_bbox
from hbu.schemas import BBox, PersonState
from hbu.utils.device import resolve_device


class PoseEstimator(ABC):
    @abstractmethod
    def estimate(self, frame: np.ndarray | None) -> list[PersonState]:
        """People with keypoints in ``pose``; track ids are stable when the backend tracks."""

    def attach(self, frame: np.ndarray | None, persons: list[PersonState], min_iou: float = 0.3) -> None:
        if not persons:
            return
        found = self.estimate(frame)
        for p in persons:
            ious = [p.bbox.iou(q.bbox) for q in found]
            if ious and max(ious) > min_iou:
                p.pose = found[int(np.argmax(ious))].pose

    def reset(self) -> None:
        """Forget tracking state (new video)."""


class YoloPoseEstimator(PoseEstimator):
    """YOLOv8n-pose with ByteTrack ids. Weights load lazily (``models/yolov8n-pose.pt``)."""

    def __init__(self, cfg) -> None:  # hbu.config.Config
        self.cfg = cfg
        self._model = None

    def _load(self):
        if self._model is None:
            from ultralytics import YOLO

            from hbu.perception.detector_tracker import _ensure_weights

            weights = _ensure_weights(self.cfg.pose.model, self.cfg.path(self.cfg.detector.weights_dir))
            self._model = YOLO(weights)
        return self._model

    def reset(self) -> None:
        self._model = None  # ultralytics keeps tracker state inside the model

    def estimate(self, frame: np.ndarray | None) -> list[PersonState]:
        if frame is None:
            return []
        res = self._load().track(
            frame,
            persist=True,
            imgsz=self.cfg.perception.imgsz,
            verbose=False,
            device=resolve_device(self.cfg.perception.device),
        )
        if not res or res[0].keypoints is None or res[0].boxes is None:
            return []
        boxes = res[0].boxes.xyxy.cpu().numpy()
        ids = res[0].boxes.id
        ids = ids.int().cpu().tolist() if ids is not None else list(range(len(boxes)))
        kps = res[0].keypoints.data.cpu().numpy()
        out = []
        for i, b in enumerate(boxes):
            k = kps[i]
            if k.shape[1] == 2:  # no confidence column
                k = np.hstack([k, np.ones((len(k), 1))])
            out.append(PersonState(track_id=int(ids[i]), bbox=BBox(*map(float, b)), pose=k))
        return out


class MockPoseEstimator(PoseEstimator):
    """Replays prepared keypoints: one list of ``(track_id, keypoints)`` per call (``None`` = nobody)."""

    def __init__(self, frames: Iterable[list[tuple[int, np.ndarray]] | None]) -> None:
        self._frames = list(frames)
        self._i = 0

    def reset(self) -> None:
        self._i = 0

    def estimate(self, frame: np.ndarray | None) -> list[PersonState]:
        if self._i >= len(self._frames):
            return []
        people = self._frames[self._i] or []
        self._i += 1
        out = []
        for tid, k in people:
            box = keypoint_bbox(k)
            if box is not None:
                out.append(PersonState(track_id=tid, bbox=box, pose=np.asarray(k, float)))
        return out


def weights_path(cfg) -> Path:
    return cfg.path(cfg.detector.weights_dir) / Path(cfg.pose.model).name

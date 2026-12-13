"""Hand landmarks (MediaPipe), geometric hand-pose labels and hand-to-person association."""

from __future__ import annotations

import logging
import math
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np

from hbu.config import HandsCfg
from hbu.schemas import BBox, HandPose, HandState, PersonState

log = logging.getLogger(__name__)

# MediaPipe landmark indices.
WRIST = 0
FINGERS = {"index": (5, 6, 8), "middle": (9, 10, 12), "ring": (13, 14, 16), "pinky": (17, 18, 20)}
THUMB_TIP, INDEX_TIP, MIDDLE_MCP = 4, 8, 9


def palm_size(landmarks: np.ndarray) -> float:
    """Wrist to middle-finger MCP distance (pixels)."""
    return float(np.linalg.norm(landmarks[MIDDLE_MCP, :2] - landmarks[WRIST, :2])) or 1.0


def finger_extended(landmarks: np.ndarray, finger: str, ratio: float) -> bool:
    _mcp, pip, tip = FINGERS[finger]
    w = landmarks[WRIST, :2]
    d_tip = np.linalg.norm(landmarks[tip, :2] - w)
    d_pip = np.linalg.norm(landmarks[pip, :2] - w)
    return bool(d_tip > ratio * d_pip)


def classify_hand_pose(landmarks: np.ndarray, extension_ratio: float = 1.15, pinch_ratio: float = 0.35) -> str:
    """Label a hand as open / fist / pinch / point from landmark geometry.

    * finger extended: tip-to-wrist distance > ``extension_ratio`` x pip-to-wrist distance
    * pinch: thumb tip close to index tip (relative to palm size) while the index
      tip is away from the palm (a fist also brings the thumb near the index)
    """
    lm = np.asarray(landmarks, dtype=float)
    size = palm_size(lm)
    ext = {f: finger_extended(lm, f, extension_ratio) for f in FINGERS}
    pinch_gap = np.linalg.norm(lm[THUMB_TIP, :2] - lm[INDEX_TIP, :2]) / size
    index_reach = np.linalg.norm(lm[INDEX_TIP, :2] - lm[WRIST, :2]) / size
    if pinch_gap < pinch_ratio and index_reach > 1.0:
        return HandPose.PINCH.value
    n_ext = sum(ext.values())
    if n_ext >= 3:
        return HandPose.OPEN.value
    if ext["index"] and n_ext == 1:
        return HandPose.POINT.value
    if n_ext == 0:
        return HandPose.FIST.value
    return HandPose.UNKNOWN.value


def make_hand_state(hand_id: int, side: str, landmarks: np.ndarray, cfg: HandsCfg, conf: float = 1.0) -> HandState:
    lm = np.asarray(landmarks, dtype=float)
    return HandState(
        hand_id=hand_id,
        side=side,
        landmarks=lm,
        bbox=BBox.from_points(lm[:, :2]),
        handedness_conf=conf,
        pose_label=classify_hand_pose(lm, cfg.finger_extension_ratio, cfg.pinch_ratio),
    )


def associate_hands(hands: list[HandState], persons: list[PersonState], max_dist_ratio: float = 0.5) -> None:
    """Attach each hand to the person whose box contains its wrist, else the nearest person.

    A hand further than ``max_dist_ratio`` x person-box diagonal from every person
    stays unassigned (``person_id`` None).
    """
    for p in persons:
        p.hands = []
    for h in hands:
        wx, wy = float(h.landmarks[WRIST, 0]), float(h.landmarks[WRIST, 1])
        inside = [p for p in persons if p.bbox.contains((wx, wy))]
        best: PersonState | None = None
        if inside:
            best = max(inside, key=lambda p: p.bbox.overlap_ratio(h.bbox) - 1e-6 * p.bbox.area)
        elif persons:
            near = min(persons, key=lambda p: p.bbox.distance_to_point(wx, wy))
            diag = math.hypot(near.bbox.width, near.bbox.height)
            if near.bbox.distance_to_point(wx, wy) <= max_dist_ratio * diag:
                best = near
        if best is not None:
            h.person_id = best.track_id
            best.hands.append(h)


class HandEstimator(ABC):
    @abstractmethod
    def estimate(self, frame: np.ndarray, frame_idx: int, timestamp: float) -> list[HandState]:
        """Detect hands in a BGR frame."""

    def reset(self) -> None:
        """Reset temporal state."""

    def close(self) -> None:
        """Release resources."""


class MediaPipeHandEstimator(HandEstimator):
    """MediaPipe Tasks ``HandLandmarker`` (VIDEO mode), or legacy ``mp.solutions.hands``.

    MediaPipe reports handedness assuming a mirrored (selfie) image; for normal
    video the labels are swapped unless ``mirrored_input`` is True.
    """

    def __init__(self, cfg: HandsCfg, model_path: Path, mirrored_input: bool = False) -> None:
        self.cfg = cfg
        self.model_path = model_path
        self.mirrored_input = mirrored_input
        self._impl: str | None = None
        self._landmarker = None
        self._last_ts = -1

    def _ensure_model(self) -> None:
        if self.model_path.is_file():
            return
        if not self.cfg.model_url:
            raise RuntimeError(f"Hand model missing at {self.model_path} and no model_url configured")
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        log.info("Downloading MediaPipe hand model to %s", self.model_path)
        urllib.request.urlretrieve(self.cfg.model_url, self.model_path)  # noqa: S310 (fixed https URL)

    def _load(self) -> None:
        if self._landmarker is not None:
            return
        import mediapipe as mp

        try:
            from mediapipe.tasks.python import BaseOptions, vision

            self._ensure_model()
            opts = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(self.model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=self.cfg.max_hands,
                min_hand_detection_confidence=self.cfg.detection_confidence,
                min_hand_presence_confidence=self.cfg.detection_confidence,
                min_tracking_confidence=self.cfg.tracking_confidence,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(opts)
            self._impl = "tasks"
        except (ImportError, AttributeError, RuntimeError, OSError) as exc:
            solutions = getattr(mp, "solutions", None)
            if solutions is None:
                raise RuntimeError(f"MediaPipe hand landmarker unavailable: {exc}") from exc
            self._landmarker = solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=self.cfg.max_hands,
                min_detection_confidence=self.cfg.detection_confidence,
                min_tracking_confidence=self.cfg.tracking_confidence,
            )
            self._impl = "legacy"
        log.info("MediaPipe hands loaded (%s API)", self._impl)

    def _side(self, label: str) -> str:
        side = label.lower()
        if not self.mirrored_input:
            side = "left" if side == "right" else "right"
        return side

    def estimate(self, frame: np.ndarray, frame_idx: int, timestamp: float) -> list[HandState]:
        self._load()
        import mediapipe as mp

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        hands: list[HandState] = []
        if self._impl == "tasks":
            ts = max(int(timestamp * 1000), self._last_ts + 1)
            self._last_ts = ts
            res = self._landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
            for i, (lms, hd) in enumerate(zip(res.hand_landmarks, res.handedness, strict=False)):
                arr = np.array([[p.x * w, p.y * h, p.z * w] for p in lms])
                cat = hd[0]
                hands.append(make_hand_state(i, self._side(cat.category_name), arr, self.cfg, float(cat.score)))
        else:
            res = self._landmarker.process(rgb)
            if res.multi_hand_landmarks:
                for i, (lms, hd) in enumerate(zip(res.multi_hand_landmarks, res.multi_handedness, strict=False)):
                    arr = np.array([[p.x * w, p.y * h, p.z * w] for p in lms.landmark])
                    cat = hd.classification[0]
                    hands.append(make_hand_state(i, self._side(cat.label), arr, self.cfg, float(cat.score)))
        return hands

    def reset(self) -> None:
        self.close()

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
            self._last_ts = -1


class MockHandEstimator(HandEstimator):
    """Replays ``{frame_idx: [(side, landmarks(21x3)), ...]}``."""

    def __init__(self, cfg: HandsCfg, script: dict[int, list[tuple[str, np.ndarray]]] | None = None) -> None:
        self.cfg = cfg
        self.script = script or {}

    def estimate(self, frame: np.ndarray, frame_idx: int, timestamp: float) -> list[HandState]:
        return [make_hand_state(i, side, lm, self.cfg) for i, (side, lm) in enumerate(self.script.get(frame_idx, []))]

"""Object detection + multi-object tracking.

``YoloDetectorTracker`` wraps Ultralytics YOLOv8 with its built-in ByteTrack
(``model.track(..., persist=True)``) and, behind ``detector.open_vocab.enabled``,
YOLO-World for open-vocabulary classes such as "kettle" or "tea bag".
``MockDetectorTracker`` replays scripted detections for tests.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from hbu.config import Config
from hbu.perception.vocabulary import ObjectVocabulary
from hbu.schemas import BBox, Detection
from hbu.utils.device import resolve_device

log = logging.getLogger(__name__)


class DetectorTracker(ABC):
    @abstractmethod
    def detect(self, frame: np.ndarray, frame_idx: int) -> list[Detection]:
        """Return canonical-labelled detections with track ids when available."""

    def reset(self) -> None:
        """Forget tracker state (new video)."""


class ModelUnavailableError(RuntimeError):
    """Raised when model weights cannot be loaded or downloaded."""


def _ensure_weights(name: str, weights_dir: Path) -> str:
    """Return a local weights path, downloading Ultralytics assets into ``weights_dir``."""
    p = Path(name)
    if p.is_file():
        return str(p)
    local = weights_dir / p.name
    if local.is_file():
        return str(local)
    weights_dir.mkdir(parents=True, exist_ok=True)
    try:
        from ultralytics.utils.downloads import attempt_download_asset

        got = attempt_download_asset(str(local))
        if Path(got).is_file():
            return str(got)
    except Exception as exc:  # network blocked, unknown asset
        raise ModelUnavailableError(
            f"Could not obtain detector weights '{name}' ({exc}). Download them manually and "
            f"place the file at {local}, or set detector.model to a local path."
        ) from exc
    raise ModelUnavailableError(f"Detector weights not found: {local}")


def class_ids(names: dict[int, str], dcfg: Any, extra_exclude: tuple[str, ...] = ()) -> list[int] | None:
    """Detector class ids to keep: every class but ``exclude`` with ``all_classes`` (addition A),
    otherwise ``classes_of_interest``. None = all classes."""
    if getattr(dcfg, "all_classes", False):
        drop = {c.lower() for c in (*dcfg.exclude, *extra_exclude)}
        return None if not drop else [i for i, n in names.items() if n.lower() not in drop]
    wanted = {c.lower() for c in dcfg.classes_of_interest}
    return [i for i, n in names.items() if n.lower() in wanted] or None


def offline_or_live(dcfg: Any, weights_dir: Path) -> str:
    """The detector for photo and video analysis (``offline_model``, when its weights are on this PC and the
    caller allows it), else the live ``model``. Nothing is downloaded at run time for the offline model."""
    if dcfg.use_offline_model and dcfg.offline_model and (weights_dir / dcfg.offline_model).is_file():
        return dcfg.offline_model
    return dcfg.model


class YoloDetectorTracker(DetectorTracker):
    def __init__(self, cfg: Config, vocab: ObjectVocabulary) -> None:
        self.cfg = cfg
        self.vocab = vocab
        self.device = resolve_device(cfg.perception.device)
        self._model = None
        self._class_ids: list[int] | None = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ModelUnavailableError("ultralytics is not installed (pip install ultralytics)") from exc
        dcfg = self.cfg.detector
        wdir = self.cfg.path(dcfg.weights_dir)
        if dcfg.open_vocab.enabled:
            from ultralytics import YOLOWorld

            self._model = YOLOWorld(_ensure_weights(dcfg.open_vocab.model, wdir))
            self._model.set_classes(list(dcfg.open_vocab.classes))
            self._class_ids = None
        else:
            name = offline_or_live(dcfg, wdir)
            self._model = YOLO(_ensure_weights(name, wdir))
            self._class_ids = class_ids(self._model.names, dcfg)
            self._conf = dcfg.offline_conf if name == dcfg.offline_model and name != dcfg.model else dcfg.conf
        log.info("Detector loaded (%s) on %s", "YOLO-World" if dcfg.open_vocab.enabled else name, self.device)

    def reset(self) -> None:
        if self._model is not None and getattr(self._model, "predictor", None) is not None:
            trackers = getattr(self._model.predictor, "trackers", None)
            if trackers:
                for t in trackers:
                    t.reset()

    def detect(self, frame: np.ndarray, frame_idx: int) -> list[Detection]:
        self._load()
        dcfg = self.cfg.detector
        results = self._model.track(
            frame,
            persist=True,
            conf=getattr(self, "_conf", dcfg.conf),
            iou=dcfg.iou,
            imgsz=self.cfg.perception.imgsz,
            device=self.device,
            classes=self._class_ids,
            tracker=f"{self.cfg.tracker.type}.yaml",
            verbose=False,
        )
        out: list[Detection] = []
        if not results:
            return out
        r = results[0]
        boxes = r.boxes
        if boxes is None or len(boxes) == 0:
            return out
        xyxy = boxes.xyxy.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        conf = boxes.conf.cpu().numpy()
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(cls)
        strict = {k.lower(): v for k, v in dcfg.class_min_conf.items()}
        for b, c, p, tid in zip(xyxy, cls, conf, ids, strict=False):
            raw = str(r.names[int(c)])
            if p < strict.get(raw.lower(), 0.0):
                continue  # an often-confused label needs more confidence
            label = self.vocab.map(raw)
            if label is None:
                continue
            out.append(
                Detection(
                    label=label,
                    conf=float(p),
                    bbox=BBox(*map(float, b)),
                    track_id=int(tid) if tid is not None else None,
                    raw_label=raw,
                )
            )
        return out


class MockDetectorTracker(DetectorTracker):
    """Replays ``{frame_idx: [(raw_label, [x1, y1, x2, y2], track_id), ...]}``."""

    def __init__(self, script: dict[int, list[tuple[str, list[float], int | None]]], vocab: ObjectVocabulary) -> None:
        self.script = script
        self.vocab = vocab
        self.calls = 0

    def detect(self, frame: np.ndarray, frame_idx: int) -> list[Detection]:
        self.calls += 1
        out = []
        for raw, box, tid in self.script.get(frame_idx, []):
            label = self.vocab.map(raw)
            if label is not None:
                out.append(Detection(label, 0.9, BBox.from_list(box), tid, raw))
        return out

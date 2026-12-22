"""Open-vocabulary object detection for objects the 80 COCO classes lack (a pen, keys, a pan...).

Default model: **YOLOE prompt-free** (``yoloe-11s-seg-pf.pt``, 27 MB, bundled in ``models/``): it
recognises a built-in list of 4,585 everyday object names (pen, pencil, phone, key, cup, glasses,
watch, remote, pan, pot, cutting board...) without any text model or internet. Its list has no
"wallet". Alternative: a YOLO-World model with ``detector.open_vocab.live_classes`` (needs the CLIP
package and a one-time download). Body parts, clothing and room surfaces are left out
(``live_ignore``): the pose model draws the person.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from hbu.schemas import BBox


def _iou(a: BBox, b: BBox) -> float:
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    union = a.width * a.height + b.width * b.height - inter
    return inter / union if union > 0 else 0.0


def merge_objects(primary: list[Any], extra: list[Any], iou: float = 0.5) -> list[Any]:
    """``primary`` plus the ``extra`` boxes that do not overlap one of them (no double boxes)."""
    return list(primary) + [e for e in extra if all(_iou(e.bbox, p.bbox) < iou for p in primary)]


class OpenVocabDetector:
    """Loads lazily; ``detect`` returns ``SeenObject``-like items (label, conf, bbox, t)."""

    def __init__(self, cfg: Any, imgsz: int = 416, conf: float = 0.3) -> None:
        self.cfg, self.imgsz, self.conf = cfg, imgsz, conf
        self._model = None
        ov = cfg.detector.open_vocab
        self.model_name = ov.live_model
        self.ignore = {s.lower() for s in ov.live_ignore}

    @property
    def prompt_free(self) -> bool:
        n = self.model_name.lower()
        return "yoloe" in n and "-pf" in n

    def available(self) -> bool:
        """The weights are on this PC (nothing is downloaded at run time when they are bundled)."""
        return (self.cfg.path(self.cfg.detector.weights_dir) / self.model_name).is_file()

    def _load(self) -> None:
        if self._model is not None:
            return
        from hbu.perception.detector_tracker import _ensure_weights

        path = _ensure_weights(self.model_name, self.cfg.path(self.cfg.detector.weights_dir))
        if self.prompt_free:
            from ultralytics import YOLOE

            self._model = YOLOE(path)  # built-in vocabulary: no text model needed
        else:
            from ultralytics import YOLOWorld

            self._model = YOLOWorld(path)
            self._model.set_classes(list(self.cfg.detector.open_vocab.live_classes))  # needs CLIP (N1)

    def detect(self, image: np.ndarray) -> list[Any]:
        from hbu.live.behaviour import SeenObject
        from hbu.utils.device import resolve_device

        self._load()
        r = self._model.predict(image, imgsz=self.imgsz, conf=self.conf,
                                device=resolve_device(self.cfg.perception.device), verbose=False)[0]  # fmt: skip
        out = []
        if r.boxes is not None:
            for b, c, p in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                               strict=True):  # fmt: skip
                label = str(r.names[int(c)]).lower()
                if label not in self.ignore:
                    out.append(SeenObject(label, float(p), BBox(*map(float, b)), 0.0))
        return out

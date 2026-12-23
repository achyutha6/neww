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


WORN_ON_HEAD = {"glasses", "sunglasses", "spectacles", "hat", "cap", "earring", "earrings", "mask", "headband"}


def off_person(objects: list[Any], persons: list[Any], max_share: float = 0.15, on: float = 0.6) -> list[Any]:
    """Drops large boxes lying mostly on a person (labels of the person, clothing or hair), and things worn on
    the head (glasses, hat: validation 2026-12-23 showed "glasses" on a face without glasses); small things in
    the hand or on the lap (a phone, a pen) stay."""
    out = []
    for o in objects:
        b, area = o.bbox, max(o.bbox.width * o.bbox.height, 1.0)
        drop = False
        for p in persons:
            pb = p.bbox
            cx, cy = (b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2
            head = pb.y1 + 0.3 * max(pb.height, 1.0)  # the top of the person's box
            if o.label.lower() in WORN_ON_HEAD and pb.x1 <= cx <= pb.x2 and pb.y1 <= cy <= head:
                drop = True
                break
            ix = max(0.0, min(b.x2, pb.x2) - max(b.x1, pb.x1))
            iy = max(0.0, min(b.y2, pb.y2) - max(b.y1, pb.y1))
            if ix * iy / area > on and area > max_share * max(pb.width * pb.height, 1.0):
                drop = True
                break
        if not drop:
            out.append(o)
    return out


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
        self.allow = {s.lower() for s in (*ov.live_allow, *ov.live_allow_more)} if ov.live_allow else set()
        self.synonyms = {k.lower(): v.lower() for k, v in ov.live_synonyms.items()}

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
                if label in self.ignore or (self.allow and label not in self.allow):
                    continue  # people, clothing, rare names: not shown (household objects only)
                out.append(SeenObject(self.synonyms.get(label, label), float(p), BBox(*map(float, b)), 0.0))
        return out

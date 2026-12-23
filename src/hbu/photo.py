"""Single photo analysis (requirement 1, Q11): people with IDs, their skeleton and posture, every
visible object, object relations and a short description. The photo is analysed in memory and
never written to disk.

The posture of one still image comes from the body-action rules on a single frame (standing,
sitting, lying down, bending, reaching); movements (walking, waving, falling) cannot be seen in
a photo and are not claimed. A partly visible body is stated, not guessed.
"""

from __future__ import annotations

import base64
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np

from hbu.assist.overlay import _text, draw_skeleton
from hbu.config import Config
from hbu.live.behaviour import SeenObject
from hbu.live.draw import draw_objects
from hbu.perception.around import around_text, objects_around
from hbu.perception.relations import relations
from hbu.pose.actions import ActionFeatureExtractor, rule_action
from hbu.pose.keypoints import missing_parts, visibility_text
from hbu.schemas import BBox, PersonState

STILL_POSTURES = {"standing", "sitting", "lying_down", "bending", "reaching"}  # visible in a still image
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

Estimate = Callable[[np.ndarray], list[PersonState]]
Detect = Callable[[np.ndarray], list[SeenObject]]


def load_models(cfg: Config, pose_model: str, detector_model: str) -> tuple[Estimate, Detect]:
    """The real pose model and object detector (all classes but ``detector.exclude`` and person)."""
    from ultralytics import YOLO

    from hbu.perception.detector_tracker import _ensure_weights, class_ids
    from hbu.utils.device import resolve_device

    wdir = cfg.path(cfg.detector.weights_dir)
    pose = YOLO(_ensure_weights(pose_model, wdir))
    from hbu.perception.detector_tracker import offline_or_live

    big = offline_or_live(cfg.detector, wdir)  # photos: the larger offline detector when it is on this PC
    det_conf = cfg.detector.offline_conf if big != cfg.detector.model else cfg.detector.conf
    det = YOLO(_ensure_weights(big if big != cfg.detector.model else detector_model, wdir))
    classes = class_ids(det.names, cfg.detector.model_copy(update={"all_classes": True}), ("person",))
    device = resolve_device(cfg.perception.device)

    def estimate(img: np.ndarray) -> list[PersonState]:
        r = pose.predict(img, imgsz=640, conf=0.35, device=device, verbose=False)[0]
        out = []
        if r.boxes is not None and r.keypoints is not None:
            kps = r.keypoints.data.cpu().numpy()
            for i, b in enumerate(r.boxes.xyxy.cpu().numpy()):
                out.append(PersonState(i + 1, BBox(*map(float, b)), pose=kps[i]))
        return out

    from hbu.perception.open_vocab import OpenVocabDetector, merge_objects, off_person

    extra = OpenVocabDetector(cfg, imgsz=640, conf=0.3)  # objects COCO lacks (a pen, keys...), when bundled

    def detect(img: np.ndarray) -> list[SeenObject]:
        coco = coco_detect(img)
        if not extra.available():
            return coco
        return merge_objects(coco, off_person(extra.detect(img), estimate(img)))

    def coco_detect(img: np.ndarray) -> list[SeenObject]:
        r = det.predict(img, imgsz=640, conf=det_conf, classes=classes, device=device, verbose=False)[0]
        out = []
        if r.boxes is not None:
            for b, c, p in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                               strict=True):  # fmt: skip
                label = str(r.names[int(c)]).lower()
                if p >= strict.get(label, 0.0):  # often-confused labels need more confidence
                    out.append(SeenObject(label, float(p), BBox(*map(float, b)), 0.0))
        return out

    strict = {k.lower(): v for k, v in cfg.detector.class_min_conf.items()}
    return estimate, detect


def posture(p: PersonState, min_conf: float = 0.3) -> str:
    """Posture in a still image, or "unclear" (no movement can be seen in one photo)."""
    if p.pose is None:
        return "unclear"
    r = ActionFeatureExtractor().update(0.0, p.pose, p.bbox)
    if r is None:
        return "unclear"
    x = r[1]
    label = rule_action(x)[0]
    if label == "bending" and x["torso_deg"] >= 55 and x["aspect"] > 1.2:
        label = "lying_down"  # one photo shows no drop: a horizontal torso in a wide body box means lying
    if label in ("standing", "sitting", "walking", "bending", "lying_down") and {"hips", "legs"} & set(
        missing_parts(p.pose, min_conf)
    ):  # only the upper body in view (e.g. a person at a table): stated, not guessed
        return "unclear"
    return label if label in STILL_POSTURES else "standing" if label == "walking" else "unclear"


def _article(name: str) -> str:
    return ("an " if name[0] in "aeiou" else "a ") + name


def describe(people: list[dict[str, Any]], objects: list[str], rels: list[str]) -> str:
    parts = []
    if not people:
        parts.append("No person is visible.")
    else:
        what = [f"person #{p['id']} {p['posture'].replace('_', ' ')}" if p["posture"] != "unclear"
                else f"person #{p['id']} (posture unclear)" for p in people]  # fmt: skip
        parts.append(f"{len(people)} {'person' if len(people) == 1 else 'people'}: {', '.join(what)}.")
    if objects:
        shown = [_article(o) for o in objects[:8]]
        listed = shown[0] if len(shown) == 1 else ", ".join(shown[:-1]) + " and " + shown[-1]
        parts.append(f"Objects: {listed}.")
    else:
        parts.append("No object was recognised.")
    if rels:
        parts.append("Where things are: " + "; ".join(rels[:4]) + ".")
    return " ".join(parts)


def analyze_photo(img: np.ndarray, cfg: Config, estimate: Estimate, detect: Detect, min_conf: float = 0.3,
                  max_labels: int = 12) -> dict[str, Any]:  # fmt: skip
    """Annotated image (base64 JPEG) and text for one photo; nothing is saved."""
    persons = sorted(estimate(img), key=lambda p: -p.bbox.area)
    people = []
    for i, p in enumerate(persons, start=1):
        people.append({
            "id": i,
            "box": [round(v, 1) for v in p.bbox.to_list()],
            "posture": posture(p, min_conf),
            "visibility": visibility_text(missing_parts(p.pose, min_conf)) if p.pose is not None else "",
        })  # fmt: skip
    from dataclasses import replace

    sure_conf = cfg.detector.sure_conf  # one image cannot be repeated: lower confidence = "possibly"
    objs = [replace(o, sure=o.conf >= sure_conf) for o in detect(img)
            if o.label not in cfg.detector.exclude and o.label != "person"]  # fmt: skip
    names: list[str] = []
    for o in sorted(objs, key=lambda o: -o.conf):
        if o.sure and o.label not in names:
            names.append(o.label)
    maybe = sorted({o.label for o in objs if not o.sure} - set(names))
    sure_objs = [o for o in objs if o.sure]
    rc = cfg.relations  # one image: no smoothing over time, so the threshold applies directly
    rel_objs = [r for r in relations(sure_objs, rc) if r.confidence >= rc.min_conf] if rc.enabled else []
    rels = [r.text for r in rel_objs]
    for info, p in zip(people, persons, strict=True):  # objects around each person, nearest first
        info["around"] = objects_around(p, sure_objs, rel_objs, min_conf=min_conf)
    out = img.copy()
    draw_objects(out, objs, max_labels)
    for info, p in zip(people, persons, strict=True):
        if p.pose is not None:
            draw_skeleton(out, p.pose, (80, 200, 80), min_conf)
        x1, y1 = int(p.bbox.x1), int(p.bbox.y1)
        cv2.rectangle(out, (x1, y1), (int(p.bbox.x2), int(p.bbox.y2)), (200, 200, 200), 1)
        _text(out, f"person #{info['id']} {info['posture'].replace('_', ' ')}", (x1, max(14, y1 - 4)), 0.5,
              (255, 255, 255), 1, bg=(60, 60, 60))  # fmt: skip
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return {
        "image": base64.b64encode(buf.tobytes()).decode() if ok else None,
        "people": people,
        "objects": [{"label": o.label, "confidence": round(o.conf, 2), "visible": o.sure,
                     "box": [round(v, 1) for v in o.bbox.to_list()]} for o in sorted(objs, key=lambda o: -o.conf)],
        "possibly": maybe,  # seen with low confidence: not described as present
        "relations": rels,
        "description": " ".join(x for x in (describe(people, names, rels),
                                             around_text(people[0]["around"], you=False) if people else "",
                                             f"Possibly also (not clear): {', '.join(maybe)}." if maybe else "")
                                if x),  # fmt: skip
        "width": int(img.shape[1]),
        "height": int(img.shape[0]),
    }

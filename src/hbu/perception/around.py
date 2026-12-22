"""Objects around a person (requirement 2): which detected objects are close to the person, nearest
first, and how: in the hand (a wrist key point inside or at the box), near the person, and where the
object is (its "on" relation, e.g. on the table). Only detected objects are listed; nothing is guessed.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from hbu.pose.keypoints import L_WRIST, R_WRIST
from hbu.schemas import BBox, PersonState

NEVER_HELD = {  # furniture and fittings: never "in the hand", even when only a small part is in view
    "chair", "computer chair", "office chair", "armchair", "stool", "table", "dining table", "desk", "couch", "sofa",
    "bed", "bench", "shelf", "bookshelf", "cabinet", "tv cabinet", "drawer", "door", "window", "curtain", "blind",
    "fridge", "oven", "stove", "sink", "microwave", "tv", "monitor", "wheelchair", "ironing board",
}


def box_gap(a: BBox, b: BBox) -> float:
    """Shortest distance between two boxes in pixels (0 when they overlap)."""
    dx = max(0.0, max(a.x1, b.x1) - min(a.x2, b.x2))
    dy = max(0.0, max(a.y1, b.y1) - min(a.y2, b.y2))
    return float((dx * dx + dy * dy) ** 0.5)


def in_hand(obj: BBox, pose: np.ndarray | None, size: float, min_conf: float = 0.3, reach: float = 0.06) -> bool:
    """A wrist key point inside the object box, or within ``reach`` body heights of it."""
    if pose is None or obj.height > 0.4 * size:  # furniture and other large things are never "in the hand"
        return False
    k = np.asarray(pose)
    for w in (L_WRIST, R_WRIST):
        if k[w, 2] >= min_conf:
            x, y = float(k[w, 0]), float(k[w, 1])
            if box_gap(obj, BBox(x, y, x, y)) <= reach * size:
                return True
    return False


def objects_around(
    person: PersonState,
    objects: list[Any],
    relations: list[Any] | None = None,
    max_distance: float = 1.5,
    min_conf: float = 0.3,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Objects within ``max_distance`` person heights of the person's box, nearest first:
    ``[{"label", "where", "distance"}]`` with ``where`` like "in the hand", "on the table", "near"."""
    size = max(person.bbox.height, 1.0)
    on = {r.subject: r.object for r in (relations or []) if r.relation == "on"}
    seen: dict[str, dict[str, Any]] = {}
    for o in objects:
        label = o.label.replace("_", " ")
        if label == "person":
            continue
        dist = box_gap(person.bbox, o.bbox) / size
        if dist > max_distance:
            continue
        held = label not in NEVER_HELD and in_hand(o.bbox, person.pose, size, min_conf)
        where = "in the hand" if held else f"on the {on[label]}" if label in on else "near"
        item = {"label": label, "where": where, "distance": round(dist, 2)}
        if label not in seen or (held, -dist) > (seen[label]["where"] == "in the hand", -seen[label]["distance"]):
            seen[label] = item
    ranked = sorted(seen.values(), key=lambda i: (i["where"] != "in the hand", i["distance"], i["label"]))
    return ranked[:limit]


def around_text(items: list[dict[str, Any]], you: bool = True) -> str:
    """E.g. "Around you: a phone in your hand, a cup on the table and a chair." ('' when empty)."""
    if not items:
        return ""

    def phrase(i: dict[str, Any]) -> str:
        name = ("an " if i["label"][0] in "aeiou" else "a ") + i["label"]
        if i["where"] == "in the hand":
            return f"{name} in your hand" if you else f"{name} in the hand"
        return f"{name} {i['where']}" if i["where"] != "near" else name

    parts = [phrase(i) for i in items]
    listed = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    return f"Around {'you' if you else 'the person'}: {listed}."


def nearest_held(wrist: tuple[float, float], objects: list[Any], size: float, reach: float = 0.06) -> str | None:
    """The object (not furniture, not large) at this wrist, if any."""
    best, best_d = None, None
    x, y = wrist
    for o in objects:
        label = o.label.replace("_", " ")
        if label == "person" or label in NEVER_HELD or o.bbox.height > 0.4 * size:
            continue
        d = box_gap(o.bbox, BBox(x, y, x, y))
        if d <= reach * size and (best_d is None or d < best_d):
            best, best_d = label, d
    return best


class HandWatcher:
    """Hand positions and movements from the pose key points (no extra model), what each hand holds, and
    "picked up" / "put down" events judged only when a fresh object scan arrives (requirement 4 and 6)."""

    MOVING = 0.3  # wrist speed in body heights per second above which the hand counts as moving

    def __init__(self, min_conf: float = 0.3) -> None:
        self.min_conf = min_conf
        self.prev: dict[str, tuple[float, float, float]] = {}  # side -> (t, x, y)
        self.held: set[str] = set()

    def hands(self, t: float, person: PersonState | None, objects: list[Any]) -> list[dict[str, Any]]:
        if person is None or person.pose is None:
            self.prev.clear()
            return []
        k = np.asarray(person.pose)
        size = max(person.bbox.height, 1.0)
        nose = k[0, :2] if k[0, 2] >= self.min_conf else None
        hips = [k[i, 1] for i in (11, 12) if k[i, 2] >= self.min_conf]
        out = []
        for side, w in (("left", L_WRIST), ("right", R_WRIST)):
            if k[w, 2] < self.min_conf:
                self.prev.pop(side, None)
                continue
            x, y = float(k[w, 0]), float(k[w, 1])
            if nose is not None and y < nose[1] - 0.05 * size:
                where = "above the head"
            elif nose is not None and np.hypot(x - nose[0], y - nose[1]) < 0.15 * size:
                where = "at the face"
            elif hips and y < min(hips):
                where = "at chest height"
            else:
                where = "low"
            moving = False
            if side in self.prev:
                t0, x0, y0 = self.prev[side]
                if t > t0:
                    moving = np.hypot(x - x0, y - y0) / size / (t - t0) > self.MOVING
            self.prev[side] = (t, x, y)
            out.append({"side": side, "position": where, "moving": bool(moving),
                        "holding": nearest_held((x, y), objects, size)})  # fmt: skip
        return out

    def scan_events(self, person: PersonState | None, objects: list[Any]) -> list[str]:
        """Call after a fresh scan: "picked up the phone" / "put down the cup" (only for objects still in view)."""
        if person is None or person.pose is None:
            return []
        k = np.asarray(person.pose)
        size = max(person.bbox.height, 1.0)
        now: set[str] = set()
        for w in (L_WRIST, R_WRIST):
            if k[w, 2] >= self.min_conf:
                label = nearest_held((float(k[w, 0]), float(k[w, 1])), objects, size)
                if label:
                    now.add(label)
        visible = {o.label.replace("_", " ") for o in objects}
        events = [f"picked up the {lab}" for lab in sorted(now - self.held)]
        events += [f"put down the {lab}" for lab in sorted((self.held - now) & visible)]
        self.held = now
        return events

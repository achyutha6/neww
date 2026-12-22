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

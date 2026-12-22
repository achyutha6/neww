"""Object-to-object relations from 2-D boxes (addition B): **on**, **next to**, **near**.

* **on**: the object's bottom edge lies in the top part of a supporting surface (table, desk,
  shelf...) and most of its width is over that surface.
* **next to**: side by side, at a similar height, with a small gap relative to their size.
* **near**: within a distance relative to the objects' size (when not next to each other).

Every relation has a confidence; only relations above ``min_conf`` are reported, and a
``RelationTracker`` smooths them over time so they do not flicker. 2-D boxes cannot always tell
"on" from "in front of" (no depth): low-confidence relations are left out rather than guessed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from hbu.config import RelationsCfg
from hbu.schemas import BBox


@dataclass(frozen=True)
class Relation:
    subject: str
    relation: str  # "on" | "next to" | "near"
    object: str
    confidence: float

    @property
    def text(self) -> str:
        return f"{self.subject} {self.relation} {self.object}"

    def to_dict(self) -> dict[str, Any]:
        return {"subject": self.subject, "relation": self.relation, "object": self.object,
                "confidence": round(self.confidence, 2), "text": self.text}  # fmt: skip


def _name(label: str) -> str:
    return label.replace("_", " ").lower()


def _overlap(a1: float, a2: float, b1: float, b2: float) -> float:
    return max(0.0, min(a2, b2) - max(a1, b1))


def on_conf(a: BBox, s: BBox, top_share: float) -> float:
    """Confidence that box ``a`` stands on surface ``s``."""
    if a.width <= 0 or s.height <= 0:
        return 0.0
    over = _overlap(a.x1, a.x2, s.x1, s.x2) / a.width
    top = s.y1 + top_share * s.height
    tol = 0.15 * max(a.height, 1.0)
    if over < 0.6 or not (s.y1 - tol <= a.y2 <= top) or a.y1 >= s.y1 + 0.5 * s.height:
        return 0.0
    return round(min(1.0, 0.5 + 0.5 * over), 3)


def next_to_conf(a: BBox, b: BBox, max_gap: float) -> float:
    """Side by side at a similar height, with a small gap relative to their size."""
    hmin, hmax = min(a.height, b.height), max(a.height, b.height)
    if hmin <= 0 or hmax / hmin > 3.0:
        return 0.0
    vert = _overlap(a.y1, a.y2, b.y1, b.y2) / hmin
    gap = max(a.x1, b.x1) - min(a.x2, b.x2)  # < 0: the boxes overlap horizontally
    size = (a.width + b.width) / 2
    if vert < 0.5 or gap > max_gap * size or gap < -0.3 * size:
        return 0.0
    return round(min(1.0, 0.5 + 0.5 * vert) * (1.0 - max(0.0, gap) / (max_gap * size + 1e-6) * 0.4), 3)


def near_conf(a: BBox, b: BBox, max_dist: float) -> float:
    ca, cb = a.center, b.center
    dist = ((ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2) ** 0.5
    size = max(a.width, a.height, b.width, b.height, 1.0)
    limit = max_dist * size
    return 0.0 if dist > limit else round(1.0 - 0.5 * dist / limit, 3)


def relations(objects: list[Any], rcfg: RelationsCfg) -> list[Relation]:
    """Relations between the objects of one frame (anything with ``label``, ``bbox`` and ``conf``).
    One box per name (the most confident); persons are left out."""
    best: dict[str, Any] = {}
    for o in objects:
        name = _name(o.label)
        if name in ("person", *rcfg.ignore) or o.conf < rcfg.min_object_conf:
            continue
        if name not in best or o.conf > best[name].conf:
            best[name] = o
    names = sorted(best)
    supports = {_name(s) for s in rcfg.surfaces}
    out: list[Relation] = []
    for a in names:
        ba = best[a].bbox
        surface = None
        for s in names:
            if s != a and s in supports and a not in supports:
                c = on_conf(ba, best[s].bbox, rcfg.top_share)
                if c > 0 and (surface is None or c > surface.confidence):
                    surface = Relation(a, "on", s, c)
        if surface is not None:
            out.append(surface)
        if a in supports:  # a table is not "near" or "next to" what stands on it
            continue
        for b in names:
            if b == a or b in supports:
                continue
            bb = best[b].bbox
            c = next_to_conf(ba, bb, rcfg.next_to_gap)
            if c > 0:
                out.append(Relation(a, "next to", b, c))
                continue
            c = near_conf(ba, bb, rcfg.near_distance)
            if c > 0:
                out.append(Relation(a, "near", b, c))
    return out


class RelationTracker:
    """Smooths relation confidences over successive frames (exponential average) and reports those at
    or above ``min_conf``; a relation must hold for ``min_seen`` updates before it is reported."""

    def __init__(self, rcfg: RelationsCfg) -> None:
        self.cfg = rcfg
        self.ema: dict[tuple[str, str, str], float] = {}
        self.seen: dict[tuple[str, str, str], int] = {}
        self.last_t: dict[tuple[str, str, str], float] = {}

    def update(self, rels: list[Relation], t: float) -> list[Relation]:
        a = self.cfg.smoothing
        now = {(r.subject, r.relation, r.object): r.confidence for r in rels}
        for key in set(self.ema) | set(now):
            c = now.get(key, 0.0)
            self.ema[key] = a * c + (1 - a) * self.ema.get(key, 0.0)
            self.seen[key] = self.seen.get(key, 0) + 1 if key in now else 0
            if key in now:
                self.last_t[key] = t
        for key in [k for k, v in self.ema.items() if v < 0.05]:
            self.ema.pop(key)
            self.seen.pop(key, None)
        return self.current()

    def current(self) -> list[Relation]:
        out = [
            Relation(*key, round(v, 2))
            for key, v in self.ema.items()
            if v >= self.cfg.min_conf and self.seen.get(key, 0) >= self.cfg.min_seen
        ]
        return sorted(out, key=lambda r: -r.confidence)

    def last_seen(self, key: tuple[str, str, str]) -> float | None:
        return self.last_t.get(key)

"""Searching, object finding and spoken locations (addition B).

* ``ObjectFinder`` remembers where each searchable object (keys, wallet, phone) was last seen:
  its relations from ``hbu.perception.relations`` (on, next to) and the time.
* ``where(name)`` answers "Your keys are on the table, next to the wallet." **only** from
  relations seen recently and above the threshold; otherwise "I can't find your keys."
  A wrong location is worse than none, so the rules favour "I can't find it".
* ``SearchDetector`` recognises searching from the body (PROPOSED definition, to be approved
  with the food-preparation definitions, Q5): within ``search_window_s`` the person reaches or
  bends at least ``min_reaches`` times, moves about (walking at least ``min_walk_s``) and looks
  around (``min_head_turns`` head turns). No speech recognition (N3).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hbu.pose.keypoints import L_SHOULDER, NOSE, R_SHOULDER
from hbu.safety.config import FinderCfg

PLURAL = {"keys", "glasses", "scissors"}


@dataclass
class Sighting:
    t: float
    on: str | None = None
    next_to: str | None = None


@dataclass
class ObjectFinder:
    cfg: FinderCfg
    last: dict[str, Sighting] = field(default_factory=dict)

    def canonical(self, label: str) -> str | None:
        """The searchable name for a detector label (e.g. "cell phone" -> "phone"), or None."""
        lab = label.lower().replace("_", " ")
        for name, aliases in self.cfg.objects.items():
            if lab == name or lab in aliases:
                return name
        return None

    def update(self, relations: list[Any], t: float) -> None:
        """``relations``: the smoothed relations of the latest scans (already above the threshold)."""
        best: dict[str, dict[str, Any]] = {}
        for r in relations:
            name = self.canonical(r.subject)
            if name is None or r.relation not in ("on", "next to"):
                continue
            slot = best.setdefault(name, {})
            if r.relation not in slot or r.confidence > slot[r.relation].confidence:
                slot[r.relation] = r
        for name, slot in best.items():
            on, nxt = slot.get("on"), slot.get("next to")
            self.last[name] = Sighting(t, on.object if on else None, nxt.object if nxt else None)

    def where(self, name: str, now: float) -> tuple[str, bool]:
        """The sentence to say and whether the object was found."""
        name = name.lower()
        s = self.last.get(name)
        if s is None or now - s.t > self.cfg.recent_s or not (s.on or s.next_to):
            return f"I can't find your {name}.", False
        verb = "are" if name in PLURAL else "is"
        parts = []
        if s.on:
            parts.append(f"on the {s.on}")
        if s.next_to:
            parts.append(f"next to the {s.next_to}")
        return f"Your {name} {verb} {', '.join(parts)}.", True


def _yaw(kps: np.ndarray, min_conf: float) -> float | None:
    """Head turn: nose offset from the shoulder midpoint, in shoulder widths (- left, + right)."""
    k = np.asarray(kps)
    if min(k[NOSE, 2], k[L_SHOULDER, 2], k[R_SHOULDER, 2]) < min_conf:
        return None
    width = abs(k[R_SHOULDER, 0] - k[L_SHOULDER, 0])
    if width < 1:
        return None
    return float((k[NOSE, 0] - (k[L_SHOULDER, 0] + k[R_SHOULDER, 0]) / 2) / width)


class SearchDetector:
    """Recognises searching for one person from body actions and head turns over a time window."""

    def __init__(self, cfg: FinderCfg, min_conf: float = 0.3) -> None:
        self.cfg, self.min_conf = cfg, min_conf
        self.actions: deque[tuple[float, str]] = deque()
        self.turns: deque[float] = deque()
        self._side = 0
        self.searching = False

    def update(self, t: float, pose: np.ndarray | None, action: str | None) -> bool:
        """Returns True when searching starts (rising edge)."""
        w = self.cfg.search_window_s
        if action:
            self.actions.append((t, action))
        if pose is not None:
            yaw = _yaw(pose, self.min_conf)
            if yaw is not None:
                side = 1 if yaw > self.cfg.head_turn else -1 if yaw < -self.cfg.head_turn else 0
                if side and side != self._side:
                    if self._side:
                        self.turns.append(t)
                    self._side = side
        while self.actions and t - self.actions[0][0] > w:
            self.actions.popleft()
        while self.turns and t - self.turns[0] > w:
            self.turns.popleft()
        was, self.searching = self.searching, self.evidence()["searching"]
        return self.searching and not was

    def evidence(self) -> dict[str, Any]:
        reaches, walk_s, prev = 0, 0.0, None
        for t, a in self.actions:
            if a in ("reaching", "bending") and (prev is None or prev[1] != a):
                reaches += 1
            if a == "walking" and prev is not None and prev[1] == "walking":
                walk_s += t - prev[0]
            prev = (t, a)
        c = self.cfg
        ok = reaches >= c.min_reaches and walk_s >= c.min_walk_s and len(self.turns) >= c.min_head_turns
        return {"searching": ok, "reaches": reaches, "walk_s": round(walk_s, 1), "head_turns": len(self.turns)}

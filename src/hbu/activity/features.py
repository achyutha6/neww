"""Fixed-length window features for activity recognition.

Per frame, :meth:`FeatureExtractor.frame_record` condenses a :class:`FrameContext`
into a small record (relations per object, object-object relations, motion of
the most active hand, held-object positions, events). A window of records is
turned into a named feature dict; :meth:`vector` orders it by
:attr:`feature_names`, so the same names feed the rule engine and the classifier.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hbu.config import Config
from hbu.interaction.relations import containment, is_above, normalized_gap
from hbu.perception.vocabulary import ObjectVocabulary
from hbu.schemas import FrameContext

HOLD_RELATIONS = ("holding", "using")
REL_TYPES = ("near", "touching", "hold", "using", "pointing_at")
POSES = ("open", "fist", "pinch", "point")
MOTION_KEYS = ("speed", "max_speed", "energy", "periodicity", "circularity", "path_length", "jerk")


@dataclass
class FrameRecord:
    frame_idx: int
    rel: dict[str, set[str]] = field(default_factory=dict)  # rel type -> object labels
    pairs: dict[str, float] = field(default_factory=dict)  # "near:a|b" -> 0/1
    near_face: set[str] = field(default_factory=set)
    hand_near_face: bool = False  # a hand (empty or not) at its person's face, e.g. bringing a pill to the mouth
    held: dict[int, tuple[str, float]] = field(default_factory=dict)  # track id -> (label, center y / diag)
    motion: dict[str, float] = field(default_factory=dict)
    poses: list[str] = field(default_factory=list)
    hold_started: bool = False
    hold_ended: bool = False
    person_aspect: float = 0.0
    person_speed: float = 0.0
    n_interactions: int = 0
    hands: int = 0  # hands visible in this frame


class FeatureExtractor:
    def __init__(self, cfg: Config, vocab: ObjectVocabulary) -> None:
        self.cfg = cfg
        self.vocab = vocab
        self.objects = vocab.object_names
        self.pairs = [tuple(p) for p in vocab.tracked_pairs]
        self.rule_pairs = [tuple(p) for p in vocab.rule_pairs]  # rule-only: kept out of feature_names
        self.groups = dict(vocab.groups)
        self.face_ratio = cfg.perception.face_region_ratio
        self.feature_names = self._names()

    def _names(self) -> list[str]:
        names: list[str] = []
        for r in REL_TYPES:
            names += [f"{r}:{o}" for o in self.objects]
            names.append(f"rel_any:{r}")
        names.append("hold:any")
        for a, b in self.pairs:
            names += [f"near:{a}|{b}", f"above:{a}|{b}", f"in:{a}|{b}"]
        names += [f"near_face:{o}" for o in self.objects]
        names.append("hand_near_face")
        names += [
            f"hand_{k}"
            for k in ("speed_mean", "speed_max", "energy", "periodicity", "circularity", "path", "jerk", "vertical")
        ]
        names += ["stillness_ratio", "held_rise", "held_drop", "held_speed", "hold_started", "hold_ended"]
        names += [f"pose:{p}" for p in POSES]
        names += ["person_aspect", "person_speed", "n_interactions"]
        return names

    # ------------------------------------------------------------------ per frame
    def frame_record(self, ctx: FrameContext) -> FrameRecord:
        diag = ctx.diag
        rec = FrameRecord(ctx.frame_idx)
        rec.rel = {r: set() for r in REL_TYPES}
        for it in ctx.interactions:
            lbl = it.object_label if it.object_label in self.objects else self._canonical(ctx, it.object_id)
            if it.relation in HOLD_RELATIONS:
                rec.rel["hold"].add(lbl)
                obj = ctx.object_by_id(it.object_id)
                if obj is not None:
                    rec.held[it.object_id] = (lbl, obj.bbox.center[1] / diag)
            if it.relation in rec.rel:
                rec.rel[it.relation].add(lbl)
        rec.n_interactions = len(ctx.interactions)
        by_label: dict[str, list] = {}
        for o in ctx.objects:
            by_label.setdefault(o.label, []).append(o)
        near_thr = self.cfg.interaction.object_near_distance

        def members(name: str) -> list:
            return [o for lab in self.vocab.members(name) for o in by_label.get(lab, [])]

        for a, b in [*self.pairs, *self.rule_pairs]:
            near = above = inside = 0.0
            for oa in members(a):
                for ob in members(b):
                    if oa.track_id == ob.track_id:
                        continue
                    if normalized_gap(oa.bbox, ob.bbox, diag) <= near_thr:
                        near = 1.0
                    if is_above(oa.bbox, ob.bbox, diag, near_thr):
                        above = 1.0
                    if containment(oa.bbox, ob.bbox) >= 0.15:
                        inside = 1.0
            rec.pairs[f"near:{a}|{b}"] = near
            rec.pairs[f"above:{a}|{b}"] = above
            rec.pairs[f"in:{a}|{b}"] = inside
        for p in ctx.persons:
            face = p.face_region(self.face_ratio)
            face = face.expand(0.3 * max(face.width, face.height))
            for o in ctx.objects:
                if face.contains(o.bbox.center):
                    rec.near_face.add(o.label)
            if any(h.person_id == p.track_id and face.contains(h.palm_center) for h in ctx.hands):
                rec.hand_near_face = True
            rec.person_aspect = max(rec.person_aspect, p.bbox.height / max(p.bbox.width, 1.0))
            rec.person_speed = max(rec.person_speed, ctx.motion.persons.get(p.track_id, 0.0))
        dom = ctx.motion.dominant_hand()
        if dom is not None:
            m = dom[1]
            rec.motion = {k: float(getattr(m, k)) for k in MOTION_KEYS}
            rec.motion["vertical"] = m.vertical
        rec.poses = [h.pose_label for h in ctx.hands]
        rec.hands = len(ctx.hands)
        for e in ctx.interaction_events:
            rel = e.interaction.relation
            if (e.kind == "started" and rel in HOLD_RELATIONS) or (
                e.kind == "changed" and rel in HOLD_RELATIONS and e.previous_relation not in HOLD_RELATIONS
            ):
                rec.hold_started = True
            if (e.kind == "ended" and rel in HOLD_RELATIONS) or (
                e.kind == "changed" and e.previous_relation in HOLD_RELATIONS and rel not in HOLD_RELATIONS
            ):
                rec.hold_ended = True
        return rec

    @staticmethod
    def _canonical(ctx: FrameContext, track_id: int) -> str:
        o = ctx.object_by_id(track_id)
        return o.label if o else "unknown"

    # ------------------------------------------------------------------ per window
    def window_features(self, records: list[FrameRecord]) -> dict[str, float]:
        n = max(1, len(records))
        f: dict[str, float] = dict.fromkeys(self.feature_names, 0.0)
        for r in REL_TYPES:
            for o in self.objects:
                f[f"{r}:{o}"] = sum(o in rec.rel.get(r, ()) for rec in records) / n
            f[f"rel_any:{r}"] = sum(bool(rec.rel.get(r)) for rec in records) / n
        f["hold:any"] = f["rel_any:hold"]
        for key in [k for k in f if k.startswith(("near:", "above:", "in:")) and "|" in k]:
            f[key] = sum(rec.pairs.get(key, 0.0) for rec in records) / n
        # rule-only features (food preparation, Step 15): pairs and held groups, outside feature_names
        for a, b in self.rule_pairs:
            for r in ("near", "above", "in"):
                key = f"{r}:{a}|{b}"
                f[key] = sum(rec.pairs.get(key, 0.0) for rec in records) / n
        for group, labels in self.groups.items():
            f[f"hold:{group}"] = sum(bool(set(labels) & rec.rel["hold"]) for rec in records) / n
        for o in self.objects:
            f[f"near_face:{o}"] = sum((o in rec.near_face) and (o in rec.rel["hold"]) for rec in records) / n
        f["hand_near_face"] = sum(rec.hand_near_face for rec in records) / n
        motions = [rec.motion for rec in records if rec.motion]
        if motions:
            f["hand_speed_mean"] = float(np.mean([m["speed"] for m in motions]))
            f["hand_speed_max"] = float(np.max([m["max_speed"] for m in motions]))
            f["hand_energy"] = float(np.mean([m["energy"] for m in motions]))
            f["hand_periodicity"] = float(np.mean([m["periodicity"] for m in motions]))
            f["hand_circularity"] = float(np.mean([m["circularity"] for m in motions]))
            f["hand_path"] = float(motions[-1]["path_length"])
            f["hand_jerk"] = float(np.mean([m["jerk"] for m in motions]))
            f["hand_vertical"] = float(motions[-1]["vertical"])
            still = self.cfg.motion.still_speed
            f["stillness_ratio"] = sum(m["speed"] < still for m in motions) / len(motions)
        else:
            f["stillness_ratio"] = 1.0
        # Net vertical displacement of each held object while held (negative y = upward).
        tracks: dict[int, list[float]] = {}
        for rec in records:
            for tid, (_, y) in rec.held.items():
                tracks.setdefault(tid, []).append(y)
        rises = [ys[0] - ys[-1] for ys in tracks.values() if len(ys) >= 2]
        if rises:
            f["held_rise"] = max(0.0, max(rises))
            f["held_drop"] = max(0.0, -min(rises))
            f["held_speed"] = float(np.mean([np.abs(np.diff(ys)).mean() for ys in tracks.values() if len(ys) >= 2]))
        f["hold_started"] = float(any(rec.hold_started for rec in records))
        f["hold_ended"] = float(any(rec.hold_ended for rec in records))
        poses = [p for rec in records for p in rec.poses]
        for p in POSES:
            f[f"pose:{p}"] = poses.count(p) / len(poses) if poses else 0.0
        f["person_aspect"] = float(np.mean([rec.person_aspect for rec in records]))
        f["person_speed"] = float(np.mean([rec.person_speed for rec in records]))
        f["n_interactions"] = float(np.mean([rec.n_interactions for rec in records]))
        # Share of frames with a visible hand. Not in feature_names (the trained classifier stays
        # valid); the activity stage uses it to say "unclear" instead of guessing.
        f["hand_visible"] = sum(rec.hands > 0 for rec in records) / n
        return f

    def vector(self, features: dict[str, float]) -> np.ndarray:
        return np.array([features.get(k, 0.0) for k in self.feature_names], dtype=float)

    def main_held_object(self, records: list[FrameRecord]) -> str | None:
        counts: dict[str, int] = {}
        for rec in records:
            for lbl, _ in rec.held.values():
                counts[lbl] = counts.get(lbl, 0) + 1
        return max(counts, key=counts.get) if counts else None

    def describe(self) -> dict[str, Any]:
        return {"n_features": len(self.feature_names), "objects": self.objects}

"""Per-frame hand-object interaction (HOI) scoring.

For every (hand, object) pair a holding score is computed from fingertip
contact, grasp-point fit, hand pose, hand/object box overlap and motion
coupling (the object moving together with the hand). Each hand holds at most
one object (the best-scoring one); a held object becomes ``using`` when its
object-specific functional cue from ``configs/interaction_rules.yaml`` is
observed (cup near the face, kettle above the cup, spoon inside the cup, ...).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from hbu.config import InteractionCfg
from hbu.interaction.relations import (
    containment,
    grasp_point,
    hand_overlap,
    is_above,
    min_fingertip_distance,
    pointing_alignment,
)
from hbu.perception.vocabulary import ObjectVocabulary
from hbu.schemas import FrameContext, HandState, PersonState, Track


@dataclass
class RawInteraction:
    hand: HandState
    obj: Track
    relation: str
    score: float
    features: dict[str, float]


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


class HOIScorer:
    def __init__(
        self,
        cfg: InteractionCfg,
        rules: dict[str, Any],
        vocab: ObjectVocabulary,
        face_ratio: float,
        still_speed: float,
        velocity_frames: int = 5,
    ) -> None:
        self.cfg = cfg
        self.rules = rules
        self.vocab = vocab
        self.face_ratio = face_ratio
        self.still_speed = still_speed
        self.weights = rules.get("hold_weights", {})
        self.grasp_poses = set(rules.get("grasp_poses", ["fist", "pinch"]))
        self.using_rules: dict[str, dict[str, Any]] = rules.get("using_rules", {})
        self._hand_hist: dict[str, deque] = {}
        self._velocity_frames = velocity_frames

    def reset(self) -> None:
        self._hand_hist.clear()

    # ------------------------------------------------------------------ helpers
    def _hand_velocity(self, hand: HandState) -> tuple[float, float]:
        dq = self._hand_hist.get(hand.key)
        if not dq or len(dq) < 2:
            return (0.0, 0.0)
        (f0, (x0, y0)), (f1, (x1, y1)) = dq[0], dq[-1]
        n = max(1, f1 - f0)
        return ((x1 - x0) / n, (y1 - y0) / n)

    def coupling(self, hv: tuple[float, float], ov: tuple[float, float], diag: float) -> float:
        hs, os_ = math.hypot(*hv) / diag, math.hypot(*ov) / diag
        if max(hs, os_) < self.still_speed * 1.5:
            return 0.5  # both still: motion says nothing
        if min(hs, os_) < 1e-9:
            return 0.0
        cos = (hv[0] * ov[0] + hv[1] * ov[1]) / (math.hypot(*hv) * math.hypot(*ov))
        return _clip01(cos) * (min(hs, os_) / max(hs, os_))

    def _person_of(self, ctx: FrameContext, hand: HandState) -> PersonState | None:
        return next((p for p in ctx.persons if p.track_id == hand.person_id), None)

    def using_cue(self, ctx: FrameContext, hand: HandState, obj: Track) -> bool:
        rule = self.using_rules.get(obj.label)
        if not rule:
            return False
        cue = rule.get("cue")
        diag = ctx.diag
        if cue == "near_face":
            person = self._person_of(ctx, hand)
            if person is None:
                return False
            face = person.face_region(self.face_ratio)
            face = face.expand(self.rules.get("face_margin", 0.3) * max(face.width, face.height))
            return face.contains(obj.bbox.center)
        targets = [o for o in ctx.objects if o.label == rule.get("target") and o.track_id != obj.track_id]
        if cue == "in_object":
            return any(containment(obj.bbox, t.bbox) >= rule.get("min_overlap", 0.15) for t in targets)
        if cue == "above_object":
            return any(is_above(obj.bbox, t.bbox, diag, self.cfg.object_near_distance) for t in targets)
        if cue == "both_hands_near":
            person = self._person_of(ctx, hand)
            hands = person.hands if person else [hand]
            return len(hands) >= 2 and all(
                min_fingertip_distance(h, obj.bbox) / diag <= self.cfg.near_distance for h in hands
            )
        return False

    # ------------------------------------------------------------------ scoring
    def score_pair(self, ctx: FrameContext, hand: HandState, obj: Track) -> dict[str, float]:
        diag = ctx.diag
        tip = min_fingertip_distance(hand, obj.bbox) / diag
        gx, gy = grasp_point(hand)
        gd = obj.bbox.distance_to_point(gx, gy) / diag
        touch = self.cfg.touch_distance
        pose = 1.0 if hand.pose_label in self.grasp_poses else (0.3 if hand.pose_label == "unknown" else 0.0)
        overlap = _clip01(hand_overlap(hand, obj.bbox) / max(self.cfg.hold_overlap, 1e-6))
        coup = self.coupling(self._hand_velocity(hand), obj.velocity, diag)
        w = self.weights
        contact = _clip01(1 - tip / touch)
        grasp_fit = _clip01(1 - gd / touch)
        hold = (
            w.get("contact", 0.25) * contact
            + w.get("grasp_fit", 0.25) * grasp_fit
            + w.get("pose", 0.2) * pose
            + w.get("overlap", 0.1) * overlap
            + w.get("coupling", 0.2) * coup
        )
        return {
            "tip": tip,
            "grasp_dist": gd,
            "contact": contact,
            "grasp_fit": grasp_fit,
            "pose": pose,
            "overlap": overlap,
            "coupling": coup,
            "hold": hold,
        }

    def update(self, ctx: FrameContext) -> list[RawInteraction]:
        for h in ctx.hands:
            dq = self._hand_hist.setdefault(h.key, deque(maxlen=self._velocity_frames + 1))
            dq.append((ctx.frame_idx, h.palm_center))
        out: list[RawInteraction] = []
        objects = [o for o in ctx.objects if self.vocab.interactive(o.label)]
        thr = self.rules.get("hold_threshold", 0.6)
        for hand in ctx.hands:
            scored = [(o, self.score_pair(ctx, hand, o)) for o in objects]
            holdable = [(o, f) for o, f in scored if f["hold"] >= thr and (f["pose"] >= 0.3 or f["coupling"] >= 0.8)]
            held = max(holdable, key=lambda of: of[1]["hold"])[0] if holdable else None
            for o, f in scored:
                if o is held:
                    rel = "using" if self.using_cue(ctx, hand, o) else "holding"
                    out.append(RawInteraction(hand, o, rel, f["hold"], f))
                elif f["contact"] >= 0.5:
                    out.append(RawInteraction(hand, o, "touching", 0.5 + 0.5 * f["contact"], f))
                elif (
                    hand.pose_label == "point"
                    and pointing_alignment(hand, o.bbox) >= self.rules.get("pointing_alignment", 0.95)
                    and f["tip"] <= self.rules.get("pointing_max_distance", 0.5)
                ):
                    out.append(RawInteraction(hand, o, "pointing_at", pointing_alignment(hand, o.bbox), f))
                elif f["tip"] <= self.cfg.near_distance:
                    out.append(
                        RawInteraction(
                            hand, o, "near", float(np.clip(1 - f["tip"] / self.cfg.near_distance, 0.1, 1)), f
                        )
                    )
        return out

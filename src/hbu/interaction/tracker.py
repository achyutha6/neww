"""Temporal stabilisation of interactions with hysteresis.

A relation starts only after ``min_start_frames`` consecutive supporting frames
and ends only after ``min_end_frames`` frames without support. A change of
relation (e.g. near -> holding) also needs ``min_start_frames`` frames.
Confidence is an exponential moving average. Start/end/change events are
emitted so later stages can react to them.
"""

from __future__ import annotations

from dataclasses import dataclass

from hbu.config import InteractionCfg
from hbu.interaction.hoi import RawInteraction
from hbu.schemas import Interaction, InteractionEvent


@dataclass
class _PairState:
    hand_key: str
    hand_side: str | None
    person_id: int | None
    object_id: int
    object_label: str
    active: str | None = None
    since: int = 0
    conf: float = 0.0
    cand: str | None = None
    cand_count: int = 0
    cand_first: int = 0
    absent: int = 0

    def interaction(self) -> Interaction:
        return Interaction(
            person_id=self.person_id,
            hand_side=self.hand_side,
            object_id=self.object_id,
            object_label=self.object_label,
            relation=self.active or "none",
            confidence=self.conf,
            since_frame=self.since,
            hand_key=self.hand_key,
        )


class InteractionTracker:
    def __init__(self, cfg: InteractionCfg) -> None:
        self.cfg = cfg
        self.states: dict[tuple[str, int], _PairState] = {}

    def reset(self) -> None:
        self.states.clear()

    def update(
        self,
        frame_idx: int,
        raw: list[RawInteraction],
        ghost_objects: set[int] | None = None,
        labels: dict[int, str] | None = None,
    ) -> tuple[list[Interaction], list[InteractionEvent]]:
        ghost_objects = ghost_objects or set()
        obs: dict[tuple[str, int], RawInteraction] = {(r.hand.key, r.obj.track_id): r for r in raw}
        events: list[InteractionEvent] = []
        a = self.cfg.ema_alpha
        for key, r in obs.items():
            if key not in self.states:
                self.states[key] = _PairState(
                    r.hand.key, r.hand.side, r.hand.person_id, r.obj.track_id, r.obj.display_label
                )
        for key in list(self.states):
            st = self.states[key]
            r = obs.get(key)
            if labels and st.object_id in labels:
                st.object_label = labels[st.object_id]
            relation = r.relation if r else "none"
            score = r.score if r else 0.0
            if r is not None:
                st.person_id = r.hand.person_id
            if st.active is None:
                if relation == "none":
                    st.cand, st.cand_count = None, 0
                    del self.states[key]
                    continue
                if relation == st.cand:
                    st.cand_count += 1
                else:
                    st.cand, st.cand_count, st.cand_first = relation, 1, frame_idx
                st.conf = score if st.cand_count == 1 else a * score + (1 - a) * st.conf
                if st.cand_count >= self.cfg.min_start_frames:
                    st.active, st.since, st.cand, st.cand_count, st.absent = relation, st.cand_first, None, 0, 0
                    events.append(InteractionEvent("started", frame_idx, st.interaction()))
                continue
            # an interaction is active
            if relation == st.active:
                st.absent, st.cand, st.cand_count = 0, None, 0
                st.conf = a * score + (1 - a) * st.conf
            elif relation == "none":
                # a held object occluded by the hand is still held
                if st.object_id in ghost_objects and st.active in ("holding", "using"):
                    continue
                st.absent += 1
                st.conf = (1 - a) * st.conf
                if st.absent >= self.cfg.min_end_frames:
                    events.append(InteractionEvent("ended", frame_idx, st.interaction()))
                    del self.states[key]
            else:
                st.absent = 0
                if relation == st.cand:
                    st.cand_count += 1
                else:
                    st.cand, st.cand_count, st.cand_first = relation, 1, frame_idx
                if st.cand_count >= self.cfg.min_start_frames:
                    prev = st.active
                    st.active, st.since, st.conf = relation, st.cand_first, score
                    st.cand, st.cand_count = None, 0
                    events.append(InteractionEvent("changed", frame_idx, st.interaction(), previous_relation=prev))
        active = [s.interaction() for s in self.states.values() if s.active is not None]
        active.sort(key=lambda i: (i.hand_key or "", i.object_id))
        return active, events

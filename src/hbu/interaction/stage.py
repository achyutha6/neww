"""Interaction stage: HOI scoring + hysteresis tracking + motion summary."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from hbu.config import Config, load_yaml
from hbu.interaction.hoi import HOIScorer
from hbu.interaction.motion import MotionAnalyzer
from hbu.interaction.tracker import InteractionTracker
from hbu.perception.vocabulary import ObjectVocabulary
from hbu.pipeline import InteractionStage
from hbu.schemas import FrameContext


class HOIInteractionStage(InteractionStage):
    def __init__(self, cfg: Config, vocab: ObjectVocabulary) -> None:
        self.cfg = cfg
        rules = load_yaml(cfg.path(cfg.interaction.rules_file)) or {}
        self.scorer = HOIScorer(
            cfg.interaction,
            rules,
            vocab,
            cfg.perception.face_region_ratio,
            cfg.motion.still_speed,
            cfg.tracker.velocity_frames,
        )
        self.tracker = InteractionTracker(cfg.interaction)
        self.motion = MotionAnalyzer(cfg.motion, cfg.video.fps_target)
        self.events: list[dict[str, Any]] = []

    def start(self, source: str | int | None, run_dir: Path | None) -> None:
        self.scorer.reset()
        self.tracker.reset()
        self.motion.reset()
        self.events = []

    def process(self, ctx: FrameContext, frame: np.ndarray | None) -> None:
        raw = self.scorer.update(ctx)
        ghosts = {o.track_id for o in ctx.objects if o.ghost}
        labels = {o.track_id: o.display_label for o in ctx.objects}
        ctx.interactions, ctx.interaction_events = self.tracker.update(ctx.frame_idx, raw, ghosts, labels)
        ctx.motion = self.motion.update(ctx)
        for e in ctx.interaction_events:
            d = e.to_dict()
            d["timestamp"] = round(ctx.timestamp, 2)
            self.events.append(d)

    def finalize(self) -> dict[str, Any]:
        return {"interaction_events": self.events}

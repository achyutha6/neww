"""Activity stage: sliding-window features -> rules + classifier -> temporal fusion."""

from __future__ import annotations

import logging
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from hbu.activity.classifier import ActivityClassifier
from hbu.activity.features import FeatureExtractor, FrameRecord
from hbu.activity.rules import RuleEngine
from hbu.activity.temporal import TemporalFusion
from hbu.config import Config, load_yaml
from hbu.perception.vocabulary import ObjectVocabulary
from hbu.pipeline import ActivityStage
from hbu.schemas import FrameContext

log = logging.getLogger(__name__)


class HybridActivityStage(ActivityStage):
    def __init__(
        self,
        cfg: Config,
        vocab: ObjectVocabulary,
        classifier: ActivityClassifier | None = None,
        mode: str = "hybrid",
        load_classifier: bool = True,
    ) -> None:
        self.cfg = cfg
        acfg = cfg.activity
        self.features = FeatureExtractor(cfg, vocab)
        spec = load_yaml(cfg.path(acfg.activities_file)) or {}
        self.activity_specs: dict[str, dict[str, Any]] = spec.get("activities", {})
        fps = cfg.video.fps_target or 15.0
        self.rules = RuleEngine(self.activity_specs, acfg.window_size / fps)
        if classifier is None and load_classifier and mode != "rules":
            classifier = ActivityClassifier.load(cfg.path(acfg.classifier_path), self.features.feature_names)
        self.classifier = classifier
        self.fusion = TemporalFusion(
            self.rules.labels,
            acfg.rule_weight,
            acfg.unknown_threshold,
            acfg.min_segment_windows,
            spec.get("fallback", "unclear"),
            mode,
        )
        self.buffer: deque[FrameRecord] = deque(maxlen=acfg.window_size)
        self.last_frame = -1
        self.window_log: list[dict[str, Any]] = []
        self.keep_windows = False

    @property
    def source(self) -> str:
        return self.fusion.source(self.classifier is not None)

    def start(self, source: str | int | None, run_dir: Path | None) -> None:
        self.buffer.clear()
        self.fusion.reset()
        self.last_frame = -1
        self.window_log = []

    def analyse_window(
        self, records: list[FrameRecord]
    ) -> tuple[list[tuple[str, float]], dict[str, list[str]], dict[str, float]]:
        feats = self.features.window_features(records)
        rule_results = self.rules.score(feats)
        clf = self.classifier.predict_proba(self.features.vector(feats)) if self.classifier else None
        ranked = self.fusion.fuse(rule_results, clf)
        evidence = {r.label: r.evidence for r in rule_results}
        return ranked, evidence, feats

    def process(self, ctx: FrameContext, frame: np.ndarray | None) -> None:
        self.buffer.append(self.features.frame_record(ctx))
        self.last_frame = ctx.frame_idx
        stride = self.cfg.activity.stride
        if (ctx.frame_idx + 1) % stride == 0 and len(self.buffer) >= stride:
            records = list(self.buffer)
            ranked, evidence, feats = self.analyse_window(records)
            if feats.get("hand_visible", 1.0) < self.cfg.activity.min_hand_visible:
                # Hands mostly out of view: no activity can be told apart, so say "unclear"
                # (an empty scene would otherwise look like resting hands = idle).
                ranked = []
                evidence = {self.fusion.fallback: ["hands not visible"]}
            held = self.features.main_held_object(records)
            participants = [f"person#{p.track_id}" for p in ctx.persons]
            objects = [held] if held else []
            # A window describes its last `window_size` frames; with center alignment its label is
            # attributed to the frames around the window centre instead of its newest frames,
            # which removes the half-window lag from segment boundaries.
            shift = (self.cfg.activity.window_size - stride) // 2 if self.cfg.activity.center_align else 0
            start = max(0, ctx.frame_idx - stride + 1 - shift)
            self.fusion.step(start, max(start, ctx.frame_idx - shift), ranked, evidence, objects, participants)
            ctx.activity_candidates = ranked[:3]
            if self.keep_windows:
                self.window_log.append(
                    {"end_frame": ctx.frame_idx, "ranked": ranked[:3], "gt": ctx.ground_truth, "features": feats}
                )
        elif self.fusion.current is not None:
            self.fusion.current.end = ctx.frame_idx
        ctx.activity = self.fusion.current_event(self.source)

    def finalize(self) -> dict[str, Any]:
        events = self.fusion.finish(self.last_frame, self.source)
        return {"activity_events": [e.to_dict() for e in events], "activity_source": self.source}

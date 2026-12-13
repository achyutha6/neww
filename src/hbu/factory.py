"""Assemble a :class:`Pipeline` from the configuration."""

from __future__ import annotations

from hbu.activity.classifier import ActivityClassifier
from hbu.activity.stage import HybridActivityStage
from hbu.assist.overlay import Overlay
from hbu.assist.stage import AssistFeedbackStage
from hbu.config import Config
from hbu.interaction.stage import HOIInteractionStage
from hbu.perception.detector_tracker import YoloDetectorTracker
from hbu.perception.hand_pose import MediaPipeHandEstimator, MockHandEstimator
from hbu.perception.stage import (
    AutoPerceptionStage,
    PoseEstimator,
    RealPerceptionStage,
    SyntheticPerceptionStage,
)
from hbu.perception.vocabulary import ObjectVocabulary, load_vocabulary
from hbu.pipeline import PassThroughStage, PerceptionStage, Pipeline, Stage
from hbu.synthetic.tea_scenario import Scenario
from hbu.vlm.backends import FallbackChain
from hbu.vlm.vlm_engine import VLMEngine


def build_real_perception(cfg: Config, vocab: ObjectVocabulary) -> RealPerceptionStage:
    detector = YoloDetectorTracker(cfg, vocab)
    if cfg.hands.backend == "mediapipe":
        hands = MediaPipeHandEstimator(cfg.hands, cfg.path(cfg.hands.model_path), cfg.hands.mirrored_input)
    else:
        hands = MockHandEstimator(cfg.hands)
    pose = PoseEstimator(cfg) if cfg.pose.enabled else None
    return RealPerceptionStage(cfg, detector, hands, vocab, pose)


def build_perception(cfg: Config, vocab: ObjectVocabulary, scenario: Scenario | None = None) -> PerceptionStage:
    if scenario is not None:
        return SyntheticPerceptionStage(cfg, vocab, scenario)
    return AutoPerceptionStage(cfg, vocab, lambda: build_real_perception(cfg, vocab))


def build_stages(
    cfg: Config,
    scenario: Scenario | None = None,
    perception: PerceptionStage | None = None,
    activity_mode: str = "hybrid",
    classifier: ActivityClassifier | None = None,
    vlm_chain: FallbackChain | None = None,
    use_vlm: bool = True,
) -> list[Stage]:
    vocab = load_vocabulary(cfg)  # with the active routine's label overrides (e.g. bottle -> pill_bottle)
    activity = HybridActivityStage(cfg, vocab, classifier=classifier, mode=activity_mode)
    feedback = AssistFeedbackStage(cfg, vocab)
    description: Stage = (
        VLMEngine(cfg, vocab, activity.rules.labels, feedback.task_context, vlm_chain)
        if use_vlm and cfg.vlm.backends
        else PassThroughStage("description")
    )
    return [
        perception or build_perception(cfg, vocab, scenario),
        HOIInteractionStage(cfg, vocab),
        activity,
        description,
        feedback,
    ]


def build_pipeline(
    cfg: Config,
    scenario: Scenario | None = None,
    perception: PerceptionStage | None = None,
    annotate: bool = True,
    **kwargs,
) -> Pipeline:
    annotator = Overlay(cfg.overlay, fps=cfg.video.fps_target) if annotate else None
    return Pipeline(cfg, build_stages(cfg, scenario, perception, **kwargs), annotator=annotator)

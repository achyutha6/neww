"""Perception stages.

* :class:`RealPerceptionStage`: detector/tracker + hand landmarker (+ optional pose).
* :class:`SyntheticPerceptionStage`: replays the tea-scene simulator's ground truth with
  configurable observation noise, so every downstream stage runs without models.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from hbu.config import Config
from hbu.perception.detector_tracker import DetectorTracker
from hbu.perception.hand_pose import HandEstimator, associate_hands, make_hand_state
from hbu.perception.tracking import TrackManager
from hbu.perception.vocabulary import ObjectVocabulary
from hbu.pipeline import PerceptionStage
from hbu.pose.estimator import YoloPoseEstimator as PoseEstimator  # optional body keypoints (pose.enabled)
from hbu.schemas import BBox, Detection, FrameContext, HandState, PersonState, Track
from hbu.synthetic.tea_scenario import Scenario, scenario_from_dict

log = logging.getLogger(__name__)


def sidecar_path(source: str | Path) -> Path:
    p = Path(str(source))
    return p.with_name(p.stem + ".gt.json")


def _split_persons(tracks: list[Track]) -> tuple[list[PersonState], list[Track]]:
    persons = [PersonState(track_id=t.track_id, bbox=t.bbox) for t in tracks if t.label == "person"]
    objects = [t for t in tracks if t.label != "person"]
    return persons, objects


def _due(ctx: FrameContext, interval_s: float, stride: int, last_t: float | None) -> bool:
    """Run a model on this frame? By real time when an interval is set, else every n-th frame."""
    if interval_s > 0:
        return last_t is None or ctx.timestamp - last_t >= interval_s - 1e-6
    return ctx.frame_idx % max(1, stride) == 0


class RealPerceptionStage(PerceptionStage):
    def __init__(
        self,
        cfg: Config,
        detector: DetectorTracker,
        hands: HandEstimator,
        vocab: ObjectVocabulary,
        pose: PoseEstimator | None = None,
    ) -> None:
        self.cfg = cfg
        self.detector = detector
        self.hands = hands
        self.vocab = vocab
        self._extra = None  # extra-object detector for objects COCO lacks (video_extra)
        self._extra_dets: list[tuple[str, float, Any]] = []
        self._last_extra_t: float | None = None
        self.pose = pose
        self.tracks = TrackManager(cfg.tracker)
        self._last_hands: list[HandState] = []
        self._last_det_t: float | None = None
        self._last_hand_t: float | None = None

    def start(self, source: str | int | None, run_dir: Path | None) -> None:
        self.tracks.reset()
        self.detector.reset()
        self.hands.reset()
        self._last_hands = []
        self._last_det_t = self._last_hand_t = None
        self._extra_dets, self._last_extra_t = [], None

    def _extra_detections(self, ctx: FrameContext, frame: np.ndarray, dets: list) -> list:
        """Objects the COCO detector lacks (cutting board, vegetables, pan...), from the bundled extra detector
        once per ``video_extra_interval_s`` and reused in between; none overlapping a COCO box or lying on a
        person. Off when the weights are missing."""
        ov = self.cfg.detector.open_vocab
        if not ov.video_extra or frame is None:
            return []
        if self._extra is None:
            from hbu.perception.open_vocab import OpenVocabDetector

            self._extra = OpenVocabDetector(self.cfg, ov.video_extra_imgsz, 0.3)
        if not self._extra.available():
            return []
        if self._last_extra_t is None or ctx.timestamp - self._last_extra_t >= ov.video_extra_interval_s - 1e-6:
            from hbu.perception.open_vocab import merge_objects, off_person

            self._last_extra_t = ctx.timestamp
            persons = [d for d in dets if d.label == "person"]
            found = off_person(self._extra.detect(frame), persons)
            self._extra_dets = [(o.label, o.conf, o.bbox) for o in merge_objects(dets, found)[len(dets):]]
        return [Detection(self.vocab.map(lab) or lab, conf, box, None, lab) for lab, conf, box in self._extra_dets]

    def process(self, ctx: FrameContext, frame: np.ndarray) -> None:
        p, h = self.cfg.perception, self.cfg.hands
        if _due(ctx, p.detect_interval_s, p.detect_stride, self._last_det_t):
            self._last_det_t = ctx.timestamp
            dets = self.detector.detect(frame, ctx.frame_idx)
            dets = dets + self._extra_detections(ctx, frame, dets)
            tracks = self.tracks.update(dets, ctx.frame_idx, ctx.frame_size)
        else:
            tracks = self.tracks.predict(ctx.frame_idx)
        persons, objects = _split_persons(tracks)
        if self.pose is not None:
            self.pose.attach(frame, persons)
        if _due(ctx, h.interval_s, h.every_n_frames, self._last_hand_t):
            self._last_hand_t = ctx.timestamp
            self._last_hands = self.hands.estimate(frame, ctx.frame_idx, ctx.timestamp)
        associate_hands(self._last_hands, persons)
        ctx.persons, ctx.objects = persons, objects
        ctx.free_hands = [h for h in self._last_hands if h.person_id is None]
        ctx.perception_source = "real"

    def close(self) -> None:
        self.hands.close()


class AutoPerceptionStage(PerceptionStage):
    """Chooses synthetic perception when the source has a ``.gt.json`` sidecar, else real.

    The real stage is built lazily, so model weights are only loaded when needed.
    """

    def __init__(self, cfg: Config, vocab: ObjectVocabulary, real_factory: Any) -> None:
        self.cfg = cfg
        self.vocab = vocab
        self.real_factory = real_factory
        self._real: RealPerceptionStage | None = None
        self._synthetic = SyntheticPerceptionStage(cfg, vocab)
        self.active: PerceptionStage | None = None

    def start(self, source: str | int | None, run_dir: Path | None) -> None:
        mode = self.cfg.perception.mode
        use_synth = mode == "synthetic" or (
            mode == "auto" and source is not None and not isinstance(source, int) and sidecar_path(source).is_file()
        )
        if use_synth:
            self.active = self._synthetic
        else:
            if self._real is None:
                self._real = self.real_factory()
            self.active = self._real
        log.info("Perception mode: %s", "synthetic" if use_synth else "real")
        self.active.start(source, run_dir)

    def process(self, ctx: FrameContext, frame: np.ndarray) -> None:
        if self.active is None:
            self.start(None, None)
        assert self.active is not None
        self.active.process(ctx, frame)

    def close(self) -> None:
        if self._real is not None:
            self._real.close()


class SyntheticPerceptionStage(PerceptionStage):
    """Ground-truth perception from a :class:`Scenario` (or a ``.gt.json`` sidecar)."""

    def __init__(self, cfg: Config, vocab: ObjectVocabulary, scenario: Scenario | None = None) -> None:
        self.cfg = cfg
        self.vocab = vocab
        self.scenario = scenario
        self.tracks = TrackManager(cfg.tracker)
        self.rng = np.random.default_rng(cfg.perception.synthetic_noise.seed)
        self._last_hands: list[HandState] = []
        self._last_det_t: float | None = None
        self._last_hand_t: float | None = None

    def start(self, source: str | int | None, run_dir: Path | None) -> None:
        self.tracks.reset()
        self.rng = np.random.default_rng(self.cfg.perception.synthetic_noise.seed)
        self._last_hands = []
        self._last_det_t = self._last_hand_t = None
        if source is not None and not isinstance(source, int):
            gt = sidecar_path(source)
            if gt.is_file():
                with open(gt, encoding="utf-8") as fh:
                    self.scenario = scenario_from_dict(json.load(fh))
        if self.scenario is None:
            raise FileNotFoundError(f"Synthetic perception needs a ground-truth sidecar next to {source}")

    def _gt_frame(self, ctx: FrameContext) -> Any:
        sc = self.scenario
        assert sc is not None
        idx = int(round(ctx.timestamp * sc.fps))
        return sc.frames[min(max(idx, 0), len(sc.frames) - 1)]

    def process(self, ctx: FrameContext, frame: np.ndarray | None) -> None:
        sc = self.scenario
        assert sc is not None, "call start() first"
        gt = self._gt_frame(ctx)
        noise = self.cfg.perception.synthetic_noise
        sx = ctx.frame_size[0] / sc.width
        sy = ctx.frame_size[1] / sc.height
        lo, hi = noise.conf_range

        def scale(box: list[float]) -> BBox:
            jit = self.rng.normal(0, noise.bbox_jitter_px, 4) if noise.bbox_jitter_px else np.zeros(4)
            return BBox(box[0] * sx + jit[0], box[1] * sy + jit[1], box[2] * sx + jit[2], box[3] * sy + jit[3])

        # The live lane's real-time intervals are simulated (ground truth is only "seen" when the
        # detector / hand model would run); the frame strides are not, so offline results are unchanged.
        if not _due(ctx, self.cfg.perception.detect_interval_s, 1, self._last_det_t):
            tracks = self.tracks.predict(ctx.frame_idx)
        else:
            self._last_det_t = ctx.timestamp
            tracks = self.tracks.update(self._detections(gt, scale, lo, hi, noise), ctx.frame_idx, ctx.frame_size)
        persons, objects = _split_persons(tracks)
        if _due(ctx, self.cfg.hands.interval_s, 1, self._last_hand_t):
            self._last_hand_t = ctx.timestamp
            self._last_hands = self._hands(gt, sx, sy, noise)
        hands = self._last_hands
        associate_hands(hands, persons)
        ctx.persons, ctx.objects = persons, objects
        ctx.free_hands = [h for h in hands if h.person_id is None]
        ctx.perception_source = "synthetic"
        ctx.ground_truth = {"activity": gt.activity, "step": gt.step, "gt_frame": gt.frame_idx}

    def _detections(self, gt: Any, scale: Any, lo: float, hi: float, noise: Any) -> list[Detection]:
        dets: list[Detection] = []
        for o in gt.objects:
            label = self.vocab.map(o["raw_label"])
            if label is None or self.rng.random() < noise.drop_prob:
                continue
            dets.append(
                Detection(label, float(self.rng.uniform(lo, hi)), scale(o["bbox"]), int(o["track_id"]), o["raw_label"])
            )
        for p in gt.persons:
            dets.append(Detection("person", 0.95, scale(p["bbox"]), 1000 + int(p["track_id"]), "person"))
        return dets

    def _hands(self, gt: Any, sx: float, sy: float, noise: Any) -> list[HandState]:
        hands: list[HandState] = []
        for i, h in enumerate(gt.hands):
            lm = np.asarray(h["landmarks"], dtype=float).copy()
            lm[:, 0] *= sx
            lm[:, 1] *= sy
            if noise.landmark_jitter_px:
                lm[:, :2] += self.rng.normal(0, noise.landmark_jitter_px, (21, 2))
            hands.append(make_hand_state(i, h["side"], lm, self.cfg.hands))
        return hands

"""Build labelled window-feature datasets.

* Synthetic: tea-making and take-medicine sessions from the simulator (all variants,
  randomised layouts/timings, perception noise) passed through the real interaction and
  feature code. Labels come from the simulator script.
* Real: clips in ``data/labeled/<activity>/*.mp4`` (whole clip = one label) and
  ``data/labeled/make_tea/*.mp4`` with a ``<clip>.json`` annotation of activity
  segments (see docs/RECORDING_GUIDE.md). Real clips need the detector and hand
  models.
"""

from __future__ import annotations

import json
import logging
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from hbu.activity.features import FeatureExtractor
from hbu.config import Config
from hbu.interaction.stage import HOIInteractionStage
from hbu.perception.stage import SyntheticPerceptionStage
from hbu.perception.vocabulary import ObjectVocabulary, load_vocabulary
from hbu.schemas import FrameContext
from hbu.synthetic import SCENARIOS, Scenario, generate_scenario, scenario_task

log = logging.getLogger(__name__)


@dataclass
class WindowDataset:
    feature_names: list[str]
    X: list[np.ndarray] = field(default_factory=list)
    y: list[str] = field(default_factory=list)
    groups: list[str] = field(default_factory=list)  # one id per sequence (for grouped CV)
    source: list[str] = field(default_factory=list)  # "synthetic" | "real"
    variant: list[str] = field(default_factory=list)
    end_frame: list[int] = field(default_factory=list)

    def add(self, x: np.ndarray, label: str, group: str, source: str, variant: str, end_frame: int) -> None:
        self.X.append(x)
        self.y.append(label)
        self.groups.append(group)
        self.source.append(source)
        self.variant.append(variant)
        self.end_frame.append(end_frame)

    def extend(self, other: WindowDataset) -> None:
        for k in ("X", "y", "groups", "source", "variant", "end_frame"):
            getattr(self, k).extend(getattr(other, k))

    def __len__(self) -> int:
        return len(self.y)

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        return (np.vstack(self.X) if self.X else np.zeros((0, len(self.feature_names))), np.array(self.y))

    def subset(self, mask: np.ndarray) -> WindowDataset:
        out = WindowDataset(self.feature_names)
        for i in np.flatnonzero(mask):
            out.add(self.X[i], self.y[i], self.groups[i], self.source[i], self.variant[i], self.end_frame[i])
        return out

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        X, y = self.arrays()
        np.savez_compressed(
            p,
            X=X,
            y=y,
            groups=np.array(self.groups),
            source=np.array(self.source),
            variant=np.array(self.variant),
            end_frame=np.array(self.end_frame),
            feature_names=np.array(self.feature_names),
        )

    @classmethod
    def load(cls, path: str | Path) -> WindowDataset:
        # NpzFile decompresses an array on every key access: read each array exactly once.
        with np.load(path, allow_pickle=False) as d:
            arrays = {k: d[k] for k in ("X", "y", "groups", "source", "variant", "end_frame", "feature_names")}
        ds = cls([str(n) for n in arrays["feature_names"]])
        ds.X = list(arrays["X"])
        ds.y = [str(v) for v in arrays["y"]]
        ds.groups = [str(v) for v in arrays["groups"]]
        ds.source = [str(v) for v in arrays["source"]]
        ds.variant = [str(v) for v in arrays["variant"]]
        ds.end_frame = [int(v) for v in arrays["end_frame"]]
        return ds

    def summary(self) -> dict[str, Any]:
        return {
            "windows": len(self),
            "sequences": len(set(self.groups)),
            "by_source": dict(Counter(self.source)),
            "by_label": dict(sorted(Counter(self.y).items())),
        }


def window_label(labels: list[str]) -> str:
    return Counter(labels).most_common(1)[0][0]


def windows_from_contexts(contexts, fe: FeatureExtractor, window: int, stride: int):
    """Yield (end_frame, features, records-labels) for every stride step of a context stream."""
    buf: deque = deque(maxlen=window)
    gts: deque = deque(maxlen=window)
    for ctx in contexts:
        buf.append(fe.frame_record(ctx))
        gts.append((ctx.ground_truth or {}).get("activity"))
        if (ctx.frame_idx + 1) % stride == 0 and len(buf) >= stride:
            yield ctx.frame_idx, fe.window_features(list(buf)), list(gts)


def synthetic_contexts(cfg: Config, vocab: ObjectVocabulary, scenario: Scenario, noise_seed: int):
    c = cfg.updated({"perception": {"synthetic_noise": {"seed": noise_seed}}})
    perc = SyntheticPerceptionStage(c, vocab, scenario)
    inter = HOIInteractionStage(c, vocab)
    perc.start(None, None)
    inter.start(None, None)
    for f in scenario.frames:
        ctx = FrameContext(f.frame_idx, f.timestamp, (scenario.width, scenario.height))
        perc.process(ctx, None)
        inter.process(ctx, None)
        yield ctx


def synthetic_dataset(
    cfg: Config,
    vocab: ObjectVocabulary,
    seeds: list[int],
    variants: tuple[str, ...] | None = None,
    scenario: str = "tea",
) -> WindowDataset:
    """Windows from simulated sessions of one scenario.

    ``vocab`` should be the vocabulary of the scenario's routine (``load_vocabulary(cfg,
    scenario_task(scenario))``) so proxy labels map as they do in the live pipeline.
    Tea keeps its historical group/variant names; other scenarios are prefixed (``medicine_normal``).
    """
    fe = FeatureExtractor(cfg, vocab)
    ds = WindowDataset(fe.feature_names)
    for variant in variants if variants is not None else SCENARIOS[scenario][1]:
        name = variant if scenario == "tea" else f"{scenario}_{variant}"
        for seed in seeds:
            sc = generate_scenario(scenario, variant, seed=seed, fps=cfg.video.fps_target, randomize=True)
            for end, feats, gts in windows_from_contexts(
                synthetic_contexts(cfg, vocab, sc, seed), fe, cfg.activity.window_size, cfg.activity.stride
            ):
                ds.add(fe.vector(feats), window_label(gts), f"syn_{name}_{seed}", "synthetic", name, end)
    return ds


def all_synthetic(cfg: Config, seeds: list[int]) -> WindowDataset:
    """Every simulated scenario (tea + medicine), each with its routine's vocabulary."""
    out: WindowDataset | None = None
    for scenario in SCENARIOS:
        ds = synthetic_dataset(cfg, load_vocabulary(cfg, scenario_task(scenario)), seeds, scenario=scenario)
        if out is None:
            out = ds
        else:
            out.extend(ds)
    assert out is not None
    return out


def load_clip_annotation(path: Path) -> list[dict[str, Any]]:
    """Segments ``[{"activity": str, "start_s": float, "end_s": float, "step": str|None}]``."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return data.get("segments", data if isinstance(data, list) else [])


def label_at(segments: list[dict[str, Any]], t: float, default: str = "idle") -> str:
    for s in segments:
        if s["start_s"] <= t <= s["end_s"]:
            return s["activity"]
    return default


def real_dataset(cfg: Config, vocab: ObjectVocabulary, labeled_dir: Path) -> WindowDataset:
    """Features from real labelled clips (requires detector + hand models)."""
    from hbu.factory import build_real_perception
    from hbu.utils.video_io import iter_frames

    fe = FeatureExtractor(cfg, vocab)
    ds = WindowDataset(fe.feature_names)
    if not labeled_dir.is_dir():
        return ds
    clips = sorted(
        p
        for p in labeled_dir.rglob("*")
        if p.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv")
        and p.relative_to(labeled_dir).parts[0] != "falls"  # fall clips: evaluated by the fall monitor only
    )
    if not clips:
        return ds
    perc = build_real_perception(cfg, vocab)
    inter = HOIInteractionStage(cfg, vocab)
    for clip in clips:
        ann = clip.with_suffix(".json")
        segments = load_clip_annotation(ann) if ann.is_file() else None
        folder_label = clip.parent.name
        if segments is None and folder_label == "make_tea":
            log.warning("Skipping %s: make_tea clips need a %s annotation", clip, ann.name)
            continue
        perc.start(str(clip), None)
        inter.start(None, None)

        def contexts(clip=clip, segments=segments, folder_label=folder_label):
            for pkt in iter_frames(clip, cfg.video.fps_target, cfg.video.resize_width):
                h, w = pkt.frame.shape[:2]
                ctx = FrameContext(pkt.frame_idx, pkt.timestamp, (w, h))
                perc.process(ctx, pkt.frame)
                inter.process(ctx, pkt.frame)
                gt = label_at(segments, pkt.timestamp) if segments else folder_label
                ctx.ground_truth = {"activity": gt}
                yield ctx

        for end, feats, gts in windows_from_contexts(contexts(), fe, cfg.activity.window_size, cfg.activity.stride):
            ds.add(fe.vector(feats), window_label(gts), f"real_{clip.stem}", "real", folder_label, end)
        log.info("Real clip %s -> %d windows total", clip.name, len(ds))
    perc.close()
    return ds

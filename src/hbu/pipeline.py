"""The processing pipeline: perception -> interaction -> activity -> description (VLM) -> feedback.

Each stage reads and enriches a shared :class:`FrameContext`. Stages are
plain objects implementing :class:`Stage`; ``hbu.factory.build_pipeline``
assembles the configured implementations.
"""

from __future__ import annotations

import json
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from hbu.assist.strings import Strings
from hbu.assist.summary import ObjectTally, summarize
from hbu.config import Config, load_yaml
from hbu.schemas import FrameContext
from hbu.utils.logging import to_jsonable, write_json
from hbu.utils.timing import StageTimer
from hbu.utils.video_io import VideoWriter, iter_frames, probe

log = logging.getLogger(__name__)


class Stage(ABC):
    """One pipeline stage. ``process`` mutates the context in place."""

    name: str = "stage"

    def start(self, source: str | int | None, run_dir: Path | None) -> None:
        """Called once before the first frame of a run."""

    @abstractmethod
    def process(self, ctx: FrameContext, frame: np.ndarray) -> None:
        """Enrich ``ctx`` for the current frame."""

    def finalize(self) -> dict[str, Any]:
        """Called after the last frame; returns data merged into the run log."""
        return {}

    def close(self) -> None:
        """Release resources (threads, models)."""


class PerceptionStage(Stage):
    """Fills ``ctx.persons`` and ``ctx.objects`` (with hands)."""

    name = "perception"


class InteractionStage(Stage):
    """Fills ``ctx.interactions``, ``ctx.interaction_events`` and ``ctx.motion``."""

    name = "interaction"


class ActivityStage(Stage):
    """Fills ``ctx.activity`` and ``ctx.activity_candidates``."""

    name = "activity"


class DescriptionStage(Stage):
    """Fills ``ctx.semantic`` (VLM) and ``ctx.caption``."""

    name = "description"


class FeedbackStage(Stage):
    """Fills ``ctx.task`` and ``ctx.feedback``."""

    name = "feedback"


class PassThroughStage(Stage):
    """A stage that does nothing; used when a layer is disabled."""

    def __init__(self, name: str) -> None:
        self.name = name

    def process(self, ctx: FrameContext, frame: np.ndarray) -> None:
        return None


@dataclass
class RunResult:
    run_dir: Path
    video_path: Path | None
    log_path: Path
    frames: int
    timing: dict[str, Any]
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_dir": str(self.run_dir),
            "video_path": str(self.video_path or ""),
            "log_path": str(self.log_path),
            "frames": self.frames,
            "timing": self.timing,
            "summary": self.summary,
        }


ProgressFn = Callable[[int, int, FrameContext], None]


class Pipeline:
    def __init__(self, cfg: Config, stages: list[Stage], annotator: Any | None = None) -> None:
        self.cfg = cfg
        self.stages = stages
        self.annotator = annotator
        self.timer = StageTimer()
        self._started = False

    # ------------------------------------------------------------------ frame level
    def start(self, source: str | int | None = None, run_dir: Path | None = None) -> None:
        self.timer = StageTimer()
        if self.annotator is not None and hasattr(self.annotator, "reset"):
            self.annotator.reset()
        for s in self.stages:
            s.start(source, run_dir)
        self.timer.start()
        self._started = True

    def process_frame(
        self, frame: np.ndarray | None, frame_idx: int, timestamp: float, frame_size: tuple[int, int] | None = None
    ) -> FrameContext:
        """Run all stages on one frame. ``frame`` may be None for image-free (synthetic) runs,
        in which case ``frame_size`` (width, height) must be given."""
        if not self._started:
            self.start()
        if frame is not None:
            h, w = frame.shape[:2]
            frame_size = (w, h)
        if frame_size is None:
            raise ValueError("frame_size is required when frame is None")
        ctx = FrameContext(frame_idx=frame_idx, timestamp=timestamp, frame_size=frame_size)
        for s in self.stages:
            with self.timer.stage(s.name):
                s.process(ctx, frame)
        self.timer.frame_done()
        return ctx

    def annotate(self, frame: np.ndarray, ctx: FrameContext) -> np.ndarray:
        if self.annotator is None:
            return frame
        with self.timer.stage("overlay"):
            return self.annotator.draw(frame, ctx)

    def finish(self) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        for s in self.stages:
            merged.update(s.finalize())
        self._started = False
        return merged

    def close(self) -> None:
        for s in self.stages:
            s.close()

    def video_summary(
        self, extra: dict[str, Any], fps: float, n_frames: int, tally: ObjectTally, synthetic: bool
    ) -> dict[str, Any]:
        """The plain-text summary of a whole analysis (requirement 10), from recorded facts only."""
        cfg = self.cfg
        specs = (load_yaml(cfg.path(cfg.activity.activities_file)) or {}).get("activities", {})
        return summarize(
            [to_jsonable(e) for e in extra.get("activity_events", [])],
            fps,
            n_frames,
            specs,
            Strings(cfg.path(cfg.assist.strings_dir), cfg.assist.language),
            objects=tally.steady(fps, cfg.assist.summary_min_object_s),
            relations=tally.steady_relations(fps, cfg.assist.summary_min_object_s),
            task=extra.get("task"),
            synthetic=synthetic,
        )

    # ------------------------------------------------------------------ whole video
    def run(
        self,
        source: str | int,
        run_dir: str | Path | None = None,
        progress: ProgressFn | None = None,
        save_video: bool | None = None,
        keep_frame_log: bool = True,
    ) -> RunResult:
        """Process a whole source and write ``annotated.mp4`` and ``log.json`` to ``run_dir``."""
        cfg = self.cfg
        run_dir = Path(run_dir) if run_dir else cfg.path(cfg.output.dir) / time.strftime("run_%Y%m%d_%H%M%S")
        run_dir.mkdir(parents=True, exist_ok=True)
        save_video = cfg.output.save_video if save_video is None else save_video
        info = probe(source)
        src_fps = info.fps or cfg.video.fps_target
        total_est = info.frame_count
        out_fps = min(cfg.video.fps_target or src_fps, src_fps) if src_fps else cfg.video.fps_target
        if total_est and total_est > 0 and src_fps:
            total_est = int(total_est * out_fps / src_fps)
        if cfg.video.max_frames:
            total_est = min(total_est, cfg.video.max_frames) if total_est > 0 else cfg.video.max_frames

        writer = VideoWriter(run_dir / "annotated.mp4", out_fps) if save_video else None
        frame_log: list[dict[str, Any]] = []
        tally = ObjectTally(relations=cfg.relations)
        self.start(source, run_dir)
        n = 0
        perception_source = "real"
        try:
            for pkt in iter_frames(source, cfg.video.fps_target, cfg.video.resize_width, cfg.video.max_frames):
                ctx = self.process_frame(pkt.frame, pkt.frame_idx, pkt.timestamp)
                perception_source = ctx.perception_source
                tally.add(ctx)
                if writer is not None:
                    writer.write(self.annotate(pkt.frame, ctx))
                if keep_frame_log:
                    frame_log.append(ctx.to_dict(compact=True))
                n += 1
                if progress:
                    progress(n, total_est, ctx)
        finally:
            if writer is not None:
                writer.close()
            extra = self.finish()
        timing = self.timer.report()
        extra["video_summary"] = self.video_summary(extra, out_fps, n, tally, perception_source == "synthetic")
        log_data: dict[str, Any] = {
            "meta": {
                "source": str(source),
                "frames": n,
                "fps_processed": out_fps,
                "perception_source": perception_source,
                "synthetic_perception": perception_source == "synthetic",
                "video_codec": writer.codec if writer else None,
                "vlm_backends": cfg.vlm.backends,
                "prompt_mode": cfg.vlm.prompt_mode,
                "active_task": cfg.assist.active_task,
            },
            "timing": timing,
            **extra,
            "frames": frame_log,
        }
        log_path = run_dir / "log.json"
        write_json(log_path, log_data)
        summary = {k: v for k, v in extra.items() if k in ("video_summary", "activity_events", "task", "feedback")}
        log.info("Processed %d frames at %.1f FPS -> %s", n, timing["fps"], run_dir)
        return RunResult(
            run_dir=run_dir,
            video_path=writer.path if writer else None,
            log_path=log_path,
            frames=n,
            timing=timing,
            summary=to_jsonable(summary),
        )


def load_run_log(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)

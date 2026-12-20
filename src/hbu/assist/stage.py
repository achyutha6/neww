"""Feedback stage: task guidance + safety + descriptions -> feedback manager -> text/audio/visual."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from hbu.assist.describer import Describer
from hbu.assist.feedback import Candidate, FeedbackManager, SafetyMonitor
from hbu.assist.strings import Strings
from hbu.assist.task_guidance import TaskRoutine, TaskStateMachine
from hbu.assist.tts import TTSChain, TTSService, build_engines
from hbu.config import Config, load_yaml
from hbu.perception.vocabulary import ObjectVocabulary
from hbu.pipeline import FeedbackStage
from hbu.schemas import Feedback, FrameContext
from hbu.vlm.prompt_builder import TaskPromptContext


class AssistFeedbackStage(FeedbackStage):
    def __init__(self, cfg: Config, vocab: ObjectVocabulary, tts: TTSService | None = None) -> None:
        self.cfg = cfg
        a = cfg.assist
        fps = cfg.video.fps_target or 15.0
        self.fps = fps
        self.strings = Strings(cfg.path(a.strings_dir), a.language)
        specs = (load_yaml(cfg.path(cfg.activity.activities_file)) or {}).get("activities", {})
        self.describer = Describer(
            specs,
            self.strings,
            a.verbosity,
            cfg.vlm.fusion.min_vlm_confidence,
            fps,
            cfg.vlm.triggers.refresh_interval_s,
        )
        self.safety = SafetyMonitor(load_yaml(cfg.path(a.safety_rules_file)) or {}, vocab, self.strings, fps)
        self.manager = FeedbackManager(a)
        self.machine: TaskStateMachine | None = None
        if a.active_task:
            routine = TaskRoutine.from_file(cfg.path(a.tasks_dir) / f"{a.active_task}.yaml")
            self.machine = TaskStateMachine(
                routine,
                self.strings,
                fps,
                a.step_confirm_windows * cfg.activity.stride,
                a.viewpoint,
                cfg.hands.mirrored_input,
            )
        audio_on = a.modalities.audio and cfg.output.save_audio
        self.tts = (
            tts
            if tts is not None
            else (TTSService(TTSChain(build_engines(a.tts_engines, a.language)), a.tts_async) if audio_on else None)
        )
        self.audio_dir: Path | None = None
        self._last_label: str | None = None
        self.descriptions: list[dict[str, Any]] = []

    def task_context(self) -> tuple[TaskPromptContext | None, set[str]]:
        return self.machine.prompt_context() if self.machine else (None, set())

    def start(self, source: str | int | None, run_dir: Path | None) -> None:
        self.manager.reset()
        if self.machine:
            self.machine.reset()
        self.audio_dir = (run_dir / "audio") if run_dir else None
        if self.audio_dir is not None and self.audio_dir.is_dir():
            for old in self.audio_dir.glob("feedback_*"):  # files from an earlier run in the same folder
                old.unlink(missing_ok=True)
        self._last_label = None
        self.descriptions = []

    def _vlm_words(self, ctx: FrameContext) -> set[str]:
        s = ctx.semantic
        if s is None or s.backend in ("mock", "none") or ctx.frame_idx - s.frame_idx > self.fps * 3:
            return set()
        words = {o.lower() for o in s.objects}
        if s.step_answer:
            words.add(s.step_answer.lower())
        return words

    def _speak(self, fb: Feedback) -> None:
        if self.tts is None or self.audio_dir is None or "audio" not in fb.modalities:
            return
        n = len(self.manager.emitted)

        def done(path: str | None, fb: Feedback = fb) -> None:
            fb.audio_path = path

        self.tts.speak(fb.text, self.audio_dir / f"feedback_{n:04d}_{fb.frame_idx}", done)

    def process(self, ctx: FrameContext, frame: np.ndarray | None) -> None:
        cands: list[Candidate] = []
        completed: set[str] = set()
        if self.machine:
            for m in self.machine.update(ctx, self._vlm_words(ctx)):
                cands.append(Candidate(m.text, m.category, m.key, m.highlight))
            completed = self.machine.done_ids
            ctx.task = self.machine.status
        cands += self.safety.check(ctx, completed)
        desc = self.describer.describe(ctx)
        ctx.caption = desc.text
        label = ctx.activity.activity_label if ctx.activity else None
        if label != self._last_label:
            self._last_label = label
            if desc.text:
                self.descriptions.append(
                    {"frame_idx": ctx.frame_idx, "timestamp": round(ctx.timestamp, 2), **desc.to_dict()}
                )
            # idle and unclear are recorded as descriptions (and in summaries) but never prompted:
            # "unclear" would otherwise be said every time the hands leave the view.
            if label and label not in ("idle", "unclear") and desc.text:
                cands.append(Candidate(desc.text, "descriptive", f"activity_{label}"))
        sem = ctx.semantic
        if sem is not None and sem.assistance_suggestion and sem.backend not in ("mock", "none"):
            # the key de-duplicates: each VLM answer is offered once
            cands.append(Candidate(sem.assistance_suggestion, "guidance", f"vlm_{sem.frame_idx}"))
        emitted = self.manager.submit(cands, ctx)
        for fb in emitted:
            self._speak(fb)
        ctx.feedback = emitted

    def finalize(self) -> dict[str, Any]:
        if self.tts is not None:
            self.tts.flush()
        out: dict[str, Any] = {
            "feedback": [f.to_dict() for f in self.manager.emitted],
            "feedback_stats": {"emitted": len(self.manager.emitted), "suppressed": dict(self.manager.suppressed)},
            "descriptions": self.descriptions,
        }
        if self.machine:
            out["task"] = {
                **self.machine.status.to_dict(),
                "completions": self.machine.completions,
                "transfers": self.machine.transfers,
            }
        return out

    def close(self) -> None:
        if self.tts is not None:
            self.tts.close()

"""Turn activities, interactions and VLM output into short, plain activity descriptions."""

from __future__ import annotations

from typing import Any

from hbu.assist.strings import Strings, sentence
from hbu.schemas import ActivityEvent, FrameContext, SceneDescription

UNCLEAR = "unclear"  # activities.yaml fallback: the activity cannot be told (requirement 8)


def _supported(name: str, event: ActivityEvent, ctx: FrameContext | None) -> bool:
    """True when the detection supports naming ``name``: the object is in view (or was held during
    the activity) and, when its name is only a guess from another detector label (e.g. a "bottle"
    taken for the kettle), that guess has been confirmed."""
    tracks = [o for o in ctx.objects if o.label == name] if ctx is not None else []
    if any(o.confirmed_label is not None or not o.raw_label or o.raw_label == o.label for o in tracks):
        return True
    return not tracks and name in event.objects


class Describer:
    def __init__(
        self,
        activity_specs: dict[str, dict[str, Any]],
        strings: Strings,
        verbosity: str,
        min_vlm_confidence: float,
        fps: float,
        vlm_max_age_s: float,
    ) -> None:
        self.specs = activity_specs
        self.strings = strings
        self.verbosity = verbosity
        self.min_vlm_confidence = min_vlm_confidence
        self.fps = fps
        self.vlm_max_age_frames = int(vlm_max_age_s * fps)

    def phrase(self, event: ActivityEvent, ctx: FrameContext | None = None) -> str:
        if event.activity_label == UNCLEAR:
            return self.strings.get("activity_unclear")
        spec = self.specs.get(event.activity_label, {})
        main = spec.get("main_object")
        obj = event.objects[0] if event.objects else ""
        if main not in (None, "held", "none"):
            obj = main
        if obj and not _supported(obj, event, ctx):
            obj = ""  # neutral wording: never name an object the detection does not support
        if not obj and spec.get("phrase_generic"):
            return spec["phrase_generic"]
        return spec.get("phrase", event.activity_label.replace("_", " ")).format(
            object=obj.replace("_", " ") or "object"
        )

    def describe(self, ctx: FrameContext) -> SceneDescription:
        events = [ctx.activity] if ctx.activity else []
        sem = ctx.semantic
        vlm_ok = (
            sem is not None
            and sem.text
            and sem.backend not in ("mock", "none")
            and sem.confidence >= self.min_vlm_confidence
            and ctx.frame_idx - sem.frame_idx <= self.vlm_max_age_frames
        )
        if ctx.activity is None:
            text, source = ("", "rule")
        else:
            text, source = self.phrase(ctx.activity, ctx), "rule"
        if vlm_ok:
            agrees = sem.activity is None or ctx.activity is None or sem.activity == ctx.activity.activity_label
            text, source = sem.text, ("hybrid" if agrees and ctx.activity else "vlm")
        if self.verbosity == "detailed" and ctx.activity and ctx.activity.evidence:
            text = f"{text} {self.strings.get('activity_detail', evidence='; '.join(ctx.activity.evidence[:2]))}"
        return SceneDescription(
            text=sentence(text),
            activity_events=events,
            prompt_used=sem.prompt if vlm_ok else None,
            source=source,
            latency_ms=sem.latency_ms if vlm_ok else 0.0,
        )

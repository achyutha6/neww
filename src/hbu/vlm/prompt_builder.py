"""Adaptive prompt generation.

Builds a scene-specific prompt from the current :class:`FrameContext`:

1. **Relevant entities only**: objects the hands interact with now, objects
   they interacted with recently, a few objects close to those, and the
   objects the next task step needs. Background detections are dropped.
2. **Structured facts**: hand relations with durations, motion summary,
   the rule/classifier hypothesis with evidence, recent events and the task
   step (e.g. "making tea, step 3 of 5").
3. **Template choice by situation**: safety_check, task_step_check,
   object_guidance, activity_verification or general_description
   (``configs/prompt_templates.yaml``).
4. **Constrained output** (JSON) and a **token budget**: low-priority fact
   lines are dropped until the prompt fits.

``build_static`` returns the generic baseline prompt used in the ablation.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from hbu.interaction.relations import normalized_gap, relative_position
from hbu.perception.vocabulary import ObjectVocabulary
from hbu.schemas import FrameContext, Track

TASK_ACTIVITIES = {"pouring", "adding_ingredient", "stirring", "drinking"}


@dataclass
class TaskPromptContext:
    """What the prompt builder needs to know about the active task routine."""

    title: str  # e.g. "making tea"
    step_number: int  # 1-based
    n_steps: int
    step_title: str
    current_verb: str  # e.g. "adding sugar"
    next_verb: str | None
    done: list[str]
    target_objects: list[str]  # canonical objects the current step needs
    activity_verbs: dict[str, str] = field(default_factory=dict)  # activity label -> verb phrase


@dataclass
class Prompt:
    text: str
    template: str
    question: str
    facts: list[str]
    entities: list[str]
    approx_tokens: int
    system: str = ""


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class PromptBuilder:
    def __init__(
        self,
        templates: dict[str, Any],
        vocab: ObjectVocabulary,
        labels: list[str],
        token_budget: int,
        low_confidence: float,
        near_distance: float,
        still_speed: float,
        fast_speed_per_s: float,
        fps: float,
        recent_s: float = 6.0,
        max_objects: int = 5,
    ) -> None:
        self.templates = templates.get("templates", {})
        self.format = templates.get("format", "").format(labels=", ".join(labels))
        self.system = templates.get("system", "")
        self.vocab = vocab
        self.labels = labels
        self.token_budget = token_budget
        self.low_confidence = low_confidence
        self.near_distance = near_distance
        self.still_speed = still_speed
        self.fast_speed_per_s = fast_speed_per_s
        self.fps = fps
        self.recent_s = recent_s
        self.max_objects = max_objects

    # ------------------------------------------------------------------ entities
    def relevant_objects(self, ctx: FrameContext, recent_ids: set[int], task: TaskPromptContext | None) -> list[Track]:
        diag = ctx.diag
        interacting = {i.object_id for i in ctx.interactions}
        chosen: dict[int, Track] = {}
        for o in ctx.objects:
            if o.track_id in interacting or o.track_id in recent_ids:
                chosen[o.track_id] = o
        anchors = [o.bbox for o in chosen.values()] + [h.bbox for h in ctx.hands]
        nearby = sorted(
            (min((normalized_gap(o.bbox, a, diag) for a in anchors), default=9.0), o.track_id, o)
            for o in ctx.objects
            if o.track_id not in chosen and self.vocab.interactive(o.label)
        )
        for gap, _, o in nearby:
            if gap <= 1.5 * self.near_distance and len(chosen) < self.max_objects:
                chosen[o.track_id] = o
        if task:
            for o in ctx.objects:
                if o.label in task.target_objects and len(chosen) < self.max_objects + 1:
                    chosen.setdefault(o.track_id, o)
        return sorted(chosen.values(), key=lambda o: (o.track_id not in interacting, o.track_id))

    # ------------------------------------------------------------------ facts
    def _object_fact(self, o: Track, objs: list[Track]) -> str:
        name = f"{o.display_label}#{o.track_id}"
        notes = []
        if o.confirmed_label is None and self.vocab.needs_confirmation(o.label, o.raw_label):
            notes.append(f"detected as '{o.raw_label}', name unconfirmed")
        others = [x for x in objs if x.track_id != o.track_id]
        if others:
            ref = min(others, key=lambda x: o.bbox.distance_to(x.bbox))
            notes.append(f"{relative_position(o.bbox, ref.bbox)} {ref.display_label}")
        return name + (f" ({', '.join(notes)})" if notes else "")

    def _hand_facts(self, ctx: FrameContext) -> list[str]:
        by_hand: dict[str, list[str]] = defaultdict(list)
        for it in ctx.interactions:
            dur = max(0.0, (ctx.frame_idx - it.since_frame) / self.fps)
            by_hand[it.hand_side or "?"].append(
                f"{it.relation.replace('_', ' ')} {it.object_label}#{it.object_id} for {dur:.1f} s"
            )
        lines = []
        for h in ctx.hands:
            rel = "; ".join(by_hand.get(h.side, [])) or "no object contact"
            lines.append(f"{h.side} hand ({h.pose_label}): {rel}")
        return lines

    def _motion_fact(self, ctx: FrameContext) -> str | None:
        dom = ctx.motion.dominant_hand()
        if dom is None:
            return None
        key, m = dom
        side = key.split("_")[-1]
        speed_s = m.speed * self.fps
        pace = "still" if m.speed < self.still_speed else ("fast" if speed_s >= self.fast_speed_per_s else "slowly")
        parts = [f"{side} hand moving {pace}" if pace != "still" else f"{side} hand still"]
        if abs(m.vertical) > 0.02:
            parts.append("upward" if m.vertical < 0 else "downward")
        if m.periodicity >= 0.45:
            parts.append("repetitive circular motion" if m.circularity > 0.2 else "repetitive motion")
        return ", ".join(parts)

    def facts(
        self, ctx: FrameContext, objs: list[Track], history: list[dict[str, Any]], task: TaskPromptContext | None
    ) -> list[tuple[int, str]]:
        """(priority, line) pairs; lower priority numbers are kept first under the budget."""
        out: list[tuple[int, str]] = []
        out.append((1, f"People: {len(ctx.persons)} person(s) in view"))
        for line in self._hand_facts(ctx):
            out.append((0, f"Hands: {line}"))
        if objs:
            out.append((1, "Objects: " + "; ".join(self._object_fact(o, objs) for o in objs)))
        if ctx.activity is not None:
            ev = "; ".join(ctx.activity.evidence[:3])
            out.append(
                (
                    0,
                    f"Hypothesis: {ctx.activity.activity_label} ({ctx.activity.confidence:.2f})"
                    + (f" - evidence: {ev}" if ev else ""),
                )
            )
            alts = [f"{a} ({s:.2f})" for a, s in ctx.activity_candidates[1:3]]
            if alts:
                out.append((2, "Alternatives: " + ", ".join(alts)))
        motion = self._motion_fact(ctx)
        if motion:
            out.append((2, f"Motion: {motion}"))
        if task:
            done = ", ".join(task.done) if task.done else "nothing yet"
            out.append(
                (1, f"Task: {task.title}, step {task.step_number} of {task.n_steps} ({task.step_title}); done: {done}")
            )
        recent = [h for h in history if ctx.timestamp - h["timestamp"] <= self.recent_s][-3:]
        if recent:
            items = [f"{ctx.timestamp - h['timestamp']:.1f} s ago {h['text']}" for h in recent]
            out.append((3, "Recent events: " + "; ".join(items)))
        return out

    # ------------------------------------------------------------------ template choice
    def hazard(self, ctx: FrameContext, completed_steps: set[str]) -> tuple[str, str] | None:
        held = [i for i in ctx.interactions if i.relation in ("holding", "using")]
        for it in held:
            obj = ctx.object_by_id(it.object_id)
            if obj is None:
                continue
            hand_m = ctx.motion.hands.get(it.hand_key or "")
            speed_s = max(obj.speed, hand_m.speed if hand_m else 0.0) * self.fps
            if obj.label == "knife":
                return "knife", "while moving" if speed_s >= self.fast_speed_per_s else "near the body"
            if self.vocab.is_hot(obj.label, completed_steps) and speed_s >= self.fast_speed_per_s:
                return f"hot {obj.display_label}", "and moving fast"
        return None

    def choose_template(
        self, ctx: FrameContext, task: TaskPromptContext | None, completed_steps: set[str]
    ) -> tuple[str, dict[str, str]]:
        hz = self.hazard(ctx, completed_steps)
        if hz:
            return "safety_check", {"hazard": hz[0], "motion": hz[1]}
        act = ctx.activity
        if task and act is not None and act.activity_label in TASK_ACTIVITIES:
            observed = task.activity_verbs.get(act.activity_label, act.activity_label.replace("_", " "))
            option_a = task.current_verb
            option_b = observed if observed != option_a else (task.next_verb or "doing something else")
            return "task_step_check", {
                "task_title": task.title,
                "step_number": str(task.step_number),
                "step_title": task.step_title,
                "observation": self.observation(ctx),
                "option_a": option_a,
                "option_b": option_b,
            }
        holding = any(i.relation in ("holding", "using") for i in ctx.interactions)
        dom = ctx.motion.dominant_hand()
        moving = dom is not None and dom[1].speed >= 3 * self.still_speed
        if task and task.target_objects and not holding and moving:
            return "object_guidance", {"target": task.target_objects[0]}
        if act is not None and act.activity_label == "unclear":
            return "general_description", {}  # no hypothesis to verify: ask what is happening
        if act is None or act.confidence < self.low_confidence:
            return "activity_verification", {"hypothesis": (act.activity_label if act else "idle").replace("_", " ")}
        return "general_description", {}

    @staticmethod
    def observation(ctx: FrameContext) -> str:
        held = [i for i in ctx.interactions if i.relation in ("holding", "using")]
        if not held:
            return "The hands are not holding anything."
        it = held[0]
        obj = ctx.object_by_id(it.object_id)
        others = [
            o for o in ctx.objects if obj is not None and o.track_id != obj.track_id and o.label not in ("table",)
        ]
        if obj is not None and others:
            ref = min(others, key=lambda o: obj.bbox.gap_to(o.bbox))
            return f"Hand holds a {it.object_label} near the {ref.display_label}."
        return f"Hand holds a {it.object_label}."

    # ------------------------------------------------------------------ build
    def build(
        self,
        ctx: FrameContext,
        history: list[dict[str, Any]] | None = None,
        task: TaskPromptContext | None = None,
        recent_ids: set[int] | None = None,
        completed_steps: set[str] | None = None,
        template: str | None = None,
    ) -> Prompt:
        history = history or []
        objs = self.relevant_objects(ctx, recent_ids or set(), task)
        name, slots = (template, {}) if template else self.choose_template(ctx, task, completed_steps or set())
        spec = self.templates[name]
        question = spec["question"].format_map(defaultdict(str, slots))
        facts = self.facts(ctx, objs, history, task)
        lines = [line for _, line in facts]
        text = spec["text"].format(facts="\n".join(lines), question=question, format=self.format)
        # Token budget: drop the lowest-priority facts first.
        for prio in (3, 2, 1):
            if approx_tokens(self.system + text) <= self.token_budget:
                break
            facts = [(p, line) for p, line in facts if p < prio]
            lines = [line for _, line in facts]
            text = spec["text"].format(facts="\n".join(lines), question=question, format=self.format)
        return Prompt(
            text=text,
            template=name,
            question=question,
            facts=lines,
            entities=[f"{o.display_label}#{o.track_id}" for o in objs],
            approx_tokens=approx_tokens(self.system + text),
            system=self.system,
        )

    def build_static(self) -> Prompt:
        spec = self.templates["static_baseline"]
        text = spec["text"].format(question=spec["question"], format=self.format, facts="")
        return Prompt(
            text=text,
            template="static_baseline",
            question=spec["question"],
            facts=[],
            entities=[],
            approx_tokens=approx_tokens(text),
            system="",
        )

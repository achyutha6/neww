"""Task routines (``configs/tasks/*.yaml``) and the task state machine.

The state machine watches the recognised activity, interactions and
object-to-object transfers, advances when a step's evidence is seen, detects
out-of-order and missed steps, and produces guidance such as
"Next: add tea to the cup. The spoon is on your left." It also gives object
guidance when the user seems to be searching (no interaction for a while).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hbu.assist.strings import Strings, sentence
from hbu.config import load_yaml
from hbu.interaction.relations import containment, direction_phrase, normalized_gap
from hbu.schemas import FrameContext, Priority, TaskStatus, TaskStepStatus, Track
from hbu.vlm.prompt_builder import TaskPromptContext


@dataclass
class TaskStep:
    id: str
    title: str
    verb: str
    instruction: str
    evidence: dict[str, Any]
    target_objects: list[str] = field(default_factory=list)
    optional: bool = False
    terminal: bool = False
    # Safety alert when the step's activity is seen again after it was done (e.g. a second dose).
    repeat_message: str = ""
    repeat_min_gap_s: float = 1.0  # a new activity segment must start this long after completion


@dataclass
class TaskRoutine:
    id: str
    title: str
    title_progressive: str
    steps: list[TaskStep]
    start_message: str = ""
    finish_message: str = ""
    finish_with_issues_message: str = ""  # closing sentence when a required step was missed
    search_timeout_s: float = 4.0
    activity_verbs: dict[str, str] = field(default_factory=dict)
    object_overrides: dict[str, str] = field(default_factory=dict)  # applied by load_vocabulary()

    @classmethod
    def from_file(cls, path: str | Path) -> TaskRoutine:
        d = load_yaml(path)
        steps = [
            TaskStep(
                id=s["id"],
                title=s["title"],
                verb=s.get("verb", s["title"]),
                instruction=s.get("instruction", s["title"]),
                evidence=s.get("evidence", {}),
                target_objects=s.get("target_objects", []),
                optional=bool(s.get("optional")),
                terminal=bool(s.get("terminal")),
                repeat_message=s.get("repeat_message", ""),
                repeat_min_gap_s=float(s.get("repeat_min_gap_s", 1.0)),
            )
            for s in d["steps"]
        ]
        return cls(
            id=d["id"],
            title=d["title"],
            title_progressive=d.get("title_progressive", d["title"]),
            steps=steps,
            start_message=d.get("start_message", ""),
            finish_message=d.get("finish_message", ""),
            finish_with_issues_message=d.get("finish_with_issues_message", ""),
            search_timeout_s=float(d.get("search_timeout_s", 4.0)),
            activity_verbs=d.get("activity_verbs", {}),
            object_overrides=d.get("object_overrides") or {},
        )


def list_routines(tasks_dir: Path) -> dict[str, TaskRoutine]:
    return {p.stem: TaskRoutine.from_file(p) for p in sorted(tasks_dir.glob("*.yaml"))}


@dataclass
class TaskMessage:
    text: str
    category: str  # guidance | correction | safety
    key: str
    highlight: list[int] = field(default_factory=list)

    @property
    def priority(self) -> int:
        return int({"safety": Priority.SAFETY, "correction": Priority.CORRECTION}.get(self.category, Priority.GUIDANCE))


class TaskStateMachine:
    def __init__(
        self,
        routine: TaskRoutine,
        strings: Strings,
        fps: float,
        confirm_frames: int,
        viewpoint: str = "facing",
        mirrored: bool = False,
    ) -> None:
        self.routine = routine
        self.strings = strings
        self.fps = fps
        self.confirm_frames = max(1, confirm_frames)
        self.viewpoint = viewpoint
        self.mirrored = mirrored
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self.status = TaskStatus(
            self.routine.id,
            self.routine.title,
            [TaskStepStatus(s.id, s.title, "upcoming", s.optional) for s in self.routine.steps],
        )
        self._refresh_current()
        self.started = False
        self.evidence_frames: dict[str, int] = {}
        self.pending_activity: dict[str, tuple[str, int]] = {}  # step id -> confirmed, still-running segment
        self.consumed_segments: set[tuple[str, int]] = set()
        self.loaded_from: dict[int, int] = {}  # held tool track id -> source object track id
        self.transfers: list[dict[str, Any]] = []
        self.last_interaction_t = 0.0
        self.completions: list[dict[str, Any]] = []
        self.repeat_frames: dict[str, int] = {}
        self.alerted_segments: set[tuple[str, int]] = set()

    @property
    def done_ids(self) -> set[str]:
        return {s.step_id for s in self.status.steps if s.status in ("done", "done_late")}

    def _step(self, step_id: str) -> TaskStep:
        return next(s for s in self.routine.steps if s.id == step_id)

    def _st(self, step_id: str) -> TaskStepStatus:
        return next(s for s in self.status.steps if s.step_id == step_id)

    def _refresh_current(self) -> None:
        idx = next(
            (i for i, s in enumerate(self.status.steps) if s.status in ("upcoming", "current", "missed")),
            len(self.status.steps),
        )
        for i, s in enumerate(self.status.steps):
            if s.status == "current" and i != idx:
                s.status = "upcoming"
        if idx < len(self.status.steps) and self.status.steps[idx].status == "upcoming":
            self.status.steps[idx].status = "current"
        self.status.current_index = idx

    def current_step(self) -> TaskStep | None:
        i = self.status.current_index
        return self.routine.steps[i] if 0 <= i < len(self.routine.steps) else None

    def prompt_context(self) -> tuple[TaskPromptContext | None, set[str]]:
        step = self.current_step()
        if step is None or self.status.finished:
            return None, self.done_ids
        nxt = next((s for s in self.routine.steps[self.status.current_index + 1 :]), None)
        return TaskPromptContext(
            title=self.routine.title_progressive,
            step_number=self.status.current_index + 1,
            n_steps=len(self.routine.steps),
            step_title=step.title,
            current_verb=step.verb,
            next_verb=nxt.verb if nxt else None,
            done=[self._step(s).verb for s in self.done_ids],
            target_objects=step.target_objects,
            activity_verbs=self.routine.activity_verbs,
        ), self.done_ids

    # ------------------------------------------------------------------ evidence
    @staticmethod
    def _object_names(track: Track | None) -> set[str]:
        """Names usable as step hints: only a VLM-confirmed name (raw detector labels such as
        'bowl' would wrongly match 'sugar bowl')."""
        if track is None or not track.confirmed_label:
            return set()
        return {track.confirmed_label.lower()}

    def _keyword_match(self, step: TaskStep, words: set[str]) -> bool:
        kws = [k.lower() for k in step.evidence.get("keywords", [])]
        return any(k in w or w in k for k in kws for w in words if w)

    def _detect_transfers(self, ctx: FrameContext) -> list[dict[str, Any]]:
        """Spoon-style transfers: a held tool touches a source object, then enters the target."""
        events = []
        specs = {tuple(sorted(s.evidence["transfer"].items())) for s in self.routine.steps if "transfer" in s.evidence}
        held_ids = {i.object_id for i in ctx.interactions if i.relation in ("holding", "using")}
        diag = ctx.diag
        for spec_items in specs:
            spec = dict(spec_items)
            for tool in (o for o in ctx.objects if o.track_id in held_ids and o.label == spec["held"]):
                for src in (o for o in ctx.objects if o.label == spec["from"]):
                    if containment(tool.bbox, src.bbox) >= 0.1 or normalized_gap(tool.bbox, src.bbox, diag) < 0.01:
                        self.loaded_from[tool.track_id] = src.track_id
                src_id = self.loaded_from.get(tool.track_id)
                if src_id is None:
                    continue
                for dst in (o for o in ctx.objects if o.label == spec["to"]):
                    if containment(tool.bbox, dst.bbox) >= 0.15:
                        events.append(
                            {
                                "frame": ctx.frame_idx,
                                "tool": tool.track_id,
                                "source": src_id,
                                "target": dst.track_id,
                                "source_track": ctx.object_by_id(src_id),
                            }
                        )
                        del self.loaded_from[tool.track_id]
                        break
        return events

    def _activity_matches(self, ev: dict[str, Any], ctx: FrameContext) -> bool:
        act = ctx.activity
        if act is None or act.activity_label not in ev.get("activities", []):
            return False
        need = set(ev.get("objects", []))
        if not need:
            return True
        # Only objects the activity is about (held ones), not objects the hand is merely near:
        # putting the spoon down next to the cup must not count as serving the cup.
        held_ids = {i.object_id for i in ctx.interactions if i.relation in ("holding", "using")}
        involved = set(act.objects) | {o.label for o in ctx.objects if o.track_id in held_ids}
        return bool(need & involved)

    def _candidates(self, ctx: FrameContext, transfers: list[dict[str, Any]]) -> list[tuple[TaskStep, str, Any]]:
        """Steps whose evidence is satisfied now: (step, evidence kind, token for consumption)."""
        out = []
        hit: set[str] = set()
        seg = (ctx.activity.activity_label, ctx.activity.start_frame) if ctx.activity else None
        # A confirmed activity completes its step when that activity segment ends, so the user
        # hears "Done: pouring water" after pouring, not in the middle of it.
        for step_id, pseg in list(self.pending_activity.items()):
            if pseg != seg:
                del self.pending_activity[step_id]
                if self._st(step_id).status not in ("done", "done_late"):
                    out.append((self._step(step_id), "activity", pseg))
        for step in self.routine.steps:
            st = self._st(step.id)
            if st.status in ("done", "done_late"):
                continue
            ev = step.evidence
            if "transfer" in ev and transfers:
                out.append((step, "transfer", transfers[0]))
                continue
            for e in (ev, ev.get("alt")):
                if not e:
                    continue
                if e.get("requires_done") and not set(e["requires_done"]) <= self.done_ids:
                    continue
                if "activities" in e and seg and seg not in self.consumed_segments and self._activity_matches(e, ctx):
                    key = f"{step.id}:act"
                    hit.add(key)
                    self.evidence_frames[key] = self.evidence_frames.get(key, 0) + 1
                    if self.evidence_frames[key] >= self.confirm_frames:
                        self.pending_activity[step.id] = seg
                    break
                if "relation" in e:
                    r = e["relation"]
                    if any(i.object_label == r["object"] and i.relation == r["relation"] for i in ctx.interactions):
                        key = f"{step.id}:rel"
                        hit.add(key)
                        self.evidence_frames[key] = self.evidence_frames.get(key, 0) + 1
                        if self.evidence_frames[key] >= self.confirm_frames:
                            out.append((step, "relation", None))
                        break
        # evidence must be continuous: counters of steps without evidence this frame restart
        self.evidence_frames = {k: v for k, v in self.evidence_frames.items() if k in hit}
        return out

    def _pick(self, cands: list[tuple[TaskStep, str, Any]], hint_words: set[str]) -> tuple[TaskStep, str, Any] | None:
        if not cands:
            return None
        if hint_words:
            keyed = [c for c in cands if self._keyword_match(c[0], hint_words)]
            if keyed:
                return keyed[0]
        return cands[0]  # routine order

    # ------------------------------------------------------------------ guidance text
    def _locate(self, ctx: FrameContext, labels: list[str]) -> tuple[str, Track] | None:
        hands = ctx.hands
        origin = hands[0].palm_center if hands else (ctx.persons[0].bbox.center if ctx.persons else None)
        if origin is None:
            return None
        held = {i.object_id for i in ctx.interactions if i.relation in ("holding", "using")}
        for label in labels:
            objs = [o for o in ctx.objects if o.label == label and o.track_id not in held]
            if objs:
                o = min(objs, key=lambda t: (t.bbox.center[0] - origin[0]) ** 2 + (t.bbox.center[1] - origin[1]) ** 2)
                return direction_phrase(origin, o.bbox, ctx.diag, self.viewpoint, self.mirrored), o
        return None

    def _next_message(self, ctx: FrameContext) -> tuple[str, list[int]]:
        step = self.current_step()
        if step is None:
            return "", []
        text = self.strings.get("next_step", instruction=step.instruction)
        loc = self._locate(ctx, step.target_objects)
        if loc:
            where, obj = loc
            text += " " + self.strings.get("object_location", object=obj.spoken_label, where=where)
            return text, [obj.track_id]
        return text, []

    # ------------------------------------------------------------------ main update
    def update(self, ctx: FrameContext, vlm_words: set[str] | None = None) -> list[TaskMessage]:
        msgs: list[TaskMessage] = []
        if self.status.finished:
            return self._repeat_alerts(ctx)  # a second dose after the routine ended still matters
        if not self.started:
            self.started = True
            step = self.current_step()
            if step and self.routine.start_message:
                msgs.append(
                    TaskMessage(
                        sentence(self.routine.start_message.format(instruction=step.instruction)),
                        "guidance",
                        "task_start",
                    )
                )
        if ctx.interactions:
            self.last_interaction_t = ctx.timestamp
        transfers = self._detect_transfers(ctx)
        self.transfers += [{k: v for k, v in t.items() if k != "source_track"} for t in transfers]
        hint = set(vlm_words or set())
        for t in transfers:
            hint |= self._object_names(t.get("source_track"))
        cands = self._candidates(ctx, transfers)
        # Several steps may complete in one frame (an activity segment ending + a transfer).
        for c in [c for c in cands if c[1] != "transfer"]:
            if not self.status.finished and self._st(c[0].id).status not in ("done", "done_late"):
                msgs += self._complete(c, ctx)
        for _ in transfers:  # each transfer completes exactly one step
            open_steps = [
                c for c in cands if c[1] == "transfer" and self._st(c[0].id).status not in ("done", "done_late")
            ]
            chosen = self._pick(open_steps, hint)
            if chosen is None or self.status.finished:
                break
            msgs += self._complete(chosen, ctx)
        msgs += self._repeat_alerts(ctx)
        msgs += self._search_help(ctx)
        return msgs

    def _ago(self, seconds: float) -> str:
        if seconds < 90:
            return self.strings.get("seconds_ago", n=max(1, int(round(seconds))))
        return self.strings.get("minutes_ago", n=int(round(seconds / 60)))

    def _repeat_alerts(self, ctx: FrameContext) -> list[TaskMessage]:
        """Safety alert when a finished step with a ``repeat_message`` happens again (a second dose)."""
        act = ctx.activity
        seg = (act.activity_label, act.start_frame) if act else None
        msgs: list[TaskMessage] = []
        hit: set[str] = set()
        for step in self.routine.steps:
            if not step.repeat_message or act is None or seg is None:
                continue
            if seg in self.consumed_segments or seg in self.alerted_segments:
                continue
            if self._st(step.id).status not in ("done", "done_late") or "activities" not in step.evidence:
                continue
            done = next((c for c in reversed(self.completions) if c["step"] == step.id), None)
            # a new segment that starts right after completion is the same action flickering, not a repeat
            if done is None or (act.start_frame - done["frame"]) / self.fps < step.repeat_min_gap_s:
                continue
            if not self._activity_matches(step.evidence, ctx):
                continue
            hit.add(step.id)
            self.repeat_frames[step.id] = self.repeat_frames.get(step.id, 0) + 1
            if self.repeat_frames[step.id] < self.confirm_frames:
                continue
            self.alerted_segments.add(seg)
            text = sentence(step.repeat_message.format(ago=self._ago(ctx.timestamp - done["timestamp"])))
            self.status.issues.append({"type": "repeated", "step": step.id, "frame": ctx.frame_idx, "message": text})
            msgs.append(TaskMessage(text, "safety", f"repeat_{step.id}_{seg[1]}"))
        self.repeat_frames = {k: v for k, v in self.repeat_frames.items() if k in hit}
        return msgs

    def _complete(self, chosen: tuple[TaskStep, str, Any], ctx: FrameContext) -> list[TaskMessage]:
        step, kind, token = chosen
        if kind == "activity":
            self.consumed_segments.add(token)
        self.pending_activity.pop(step.id, None)
        self.evidence_frames = {k: v for k, v in self.evidence_frames.items() if not k.startswith(step.id + ":")}
        st = self._st(step.id)
        order = [s.id for s in self.routine.steps]
        idx = order.index(step.id)
        msgs: list[TaskMessage] = []
        record = {"step": step.id, "frame": ctx.frame_idx, "timestamp": round(ctx.timestamp, 2), "evidence": kind}
        if st.status == "missed":
            st.status = "done_late"
            self.status.issues.append(
                {
                    "type": "done_late",
                    "step": step.id,
                    "frame": ctx.frame_idx,
                    "message": self.strings.get("done_late", step=step.verb),
                }
            )
            msgs.append(
                TaskMessage(sentence(self.strings.get("done_late", step=step.verb)), "guidance", f"late_{step.id}")
            )
        else:
            st.status = "done"
            earlier = [s for s in self.routine.steps[:idx] if self._st(s.id).status in ("upcoming", "current")]
            required = [s for s in earlier if not s.optional]
            for s in earlier:
                self._st(s.id).status = "skipped_optional" if s.optional else "missed"
            if required:
                names = ", ".join(s.verb for s in required)
                issue_type = "missed" if step.terminal else "out_of_order"
                if step.terminal:
                    text = self.strings.get("missed_step", steps=names)
                else:
                    text = (
                        self.strings.get("out_of_order", did=step.verb, skipped=names)
                        + " "
                        + self.strings.get("remember_step", instruction=required[0].instruction)
                    )
                self.status.issues.append(
                    {
                        "type": issue_type,
                        "step": step.id,
                        "skipped": [s.id for s in required],
                        "frame": ctx.frame_idx,
                        "message": text,
                    }
                )
                msgs.append(TaskMessage(sentence(text), "correction", f"{issue_type}_{step.id}"))
        st.completed_frame = ctx.frame_idx
        self.completions.append(record)
        self._refresh_current()
        if step.terminal or self.status.current_index >= len(self.routine.steps):
            self.status.finished = True
            for s in self.status.steps:
                if s.status in ("upcoming", "current"):
                    s.status = "skipped_optional" if s.optional else "missed"
            missed = [
                s
                for s in self.routine.steps
                if self._st(s.id).status == "missed"
                and not any(i.get("type") == "missed" and s.id in i.get("skipped", []) for i in self.status.issues)
            ]
            if missed:
                text = self.strings.get("missed_step", steps=", ".join(s.verb for s in missed))
                self.status.issues.append(
                    {
                        "type": "missed",
                        "step": step.id,
                        "skipped": [s.id for s in missed],
                        "frame": ctx.frame_idx,
                        "message": text,
                    }
                )
                msgs.append(TaskMessage(sentence(text), "correction", "missed_final"))
            finish = self.routine.finish_message or "Done."
            corrections = [m for m in msgs if m.category == "correction"]
            if corrections:
                # One combined message: the feedback manager says at most one non-safety message per
                # frame, so a separate finish message could be held back until after the video ends.
                closing = self.routine.finish_with_issues_message or finish
                text = " ".join(m.text for m in corrections) + " " + closing
                msgs = [m for m in msgs if m.category != "correction"]
                msgs.append(TaskMessage(text, "correction", "task_finished_with_issues"))
            elif self.status.issues and self.routine.finish_with_issues_message:
                # e.g. a second dose earlier on: "Medicine taken. Well done." would be wrong
                msgs.append(TaskMessage(self.routine.finish_with_issues_message, "guidance", "task_finished"))
            else:
                msgs.append(TaskMessage(finish, "guidance", "task_finished"))
            return msgs
        done_text = self.strings.get("step_done", done=step.verb)
        nxt, hl = self._next_message(ctx)
        msgs.append(TaskMessage(sentence(f"{done_text} {nxt}".strip()), "guidance", f"next_after_{step.id}", hl))
        return msgs

    def _search_help(self, ctx: FrameContext) -> list[TaskMessage]:
        step = self.current_step()
        if step is None or not step.target_objects:
            return []
        idle_for = ctx.timestamp - self.last_interaction_t
        dom = ctx.motion.dominant_hand()
        moving = dom is not None and dom[1].speed > 0.004
        if idle_for < self.routine.search_timeout_s or not moving:
            return []
        loc = self._locate(ctx, step.target_objects)
        if loc is None:
            return []
        where, obj = loc
        text = self.strings.get("search_help", object=obj.spoken_label, where=where)
        return [TaskMessage(sentence(text), "guidance", f"search_{step.id}", [obj.track_id])]

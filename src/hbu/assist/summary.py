"""Plain-text summary of a whole video analysis (requirement 10, C4).

Built only from what the analysis recorded: the smoothed activity segments, the objects the
detector saw steadily, and the routine result when a routine ran. Nothing is inferred beyond
that: a scene label such as "preparing food" needs the approved definitions of Step 15, and an
object guessed from another detector label (a "bottle" taken for the kettle) is named by its
detector label until it is confirmed, as in the live descriptions.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from hbu.assist.strings import Strings
from hbu.schemas import FrameContext

IDLE, UNCLEAR = "idle", "unclear"
FOOD_PREP = ("cutting", "mixing", "cooking")  # PROPOSED definitions (docs/ACTIVITY_DEFINITIONS.md)
FOOD = {"carrot", "broccoli", "apple", "orange", "banana", "tomato", "onion", "potato", "vegetables", "vegetable",
        "food", "bread", "sandwich", "pizza", "cake"}  # fmt: skip
DONE = ("done", "done_late")


class ObjectTally:
    """Counts, per frame, the objects in view under the name the detection supports."""

    def __init__(self, ignore: tuple[str, ...] = ("person",), relations: Any = None) -> None:
        self.ignore = set(ignore)
        self.frames: Counter[str] = Counter()
        self.rel_frames: Counter[str] = Counter()  # frames each reported relation held (addition B)
        self.rel_cfg = relations if relations is not None and relations.enabled else None
        self._rel_tracker = None
        if self.rel_cfg is not None:
            from hbu.perception.relations import RelationTracker

            self._rel_tracker = RelationTracker(self.rel_cfg)

    def add(self, ctx: FrameContext) -> None:
        names = set()
        if self._rel_tracker is not None:
            from hbu.perception.relations import relations

            seen = [o for o in ctx.objects if not o.ghost]
            held = self._rel_tracker.update(relations(seen, self.rel_cfg), ctx.timestamp)
            self.rel_frames.update({r.text for r in held})
        for o in ctx.objects:
            if o.ghost:
                continue
            plain = o.confirmed_label is not None or not o.raw_label or o.raw_label == o.label
            name = (o.confirmed_label or o.label) if plain else o.raw_label
            if name and name not in self.ignore:
                names.add(name)
        self.frames.update(names)

    def steady(self, fps: float, min_s: float) -> list[str]:
        """Objects seen for at least ``min_s`` seconds in total, most seen first (ties by name)."""
        need = max(1, round(min_s * fps))
        return [n for n, c in sorted(self.frames.items(), key=lambda kv: (-kv[1], kv[0])) if c >= need]

    def steady_relations(self, fps: float, min_s: float, limit: int = 6) -> list[str]:
        """Relations that held for at least ``min_s`` seconds in total, longest first."""
        need = max(1, round(min_s * fps))
        ranked = sorted(self.rel_frames.items(), key=lambda kv: (-kv[1], kv[0]))
        return [n for n, c in ranked if c >= need][:limit]


def scene_sentence(events: list[dict[str, Any]], fps: float, objects: list[str], min_s: float) -> str:
    """E.g. "The person is cutting vegetables and preparing food." (reference scenario), only when a
    food-preparation activity was recognised for at least ``min_s``; "vegetables" only if food was detected."""
    long_enough = [e for e in events if (e["end_frame"] - e["start_frame"] + 1) / fps >= min_s]
    labels = [e["activity_label"] for e in long_enough if e["activity_label"] in FOOD_PREP]
    if not labels:
        return ""
    first = labels[0]
    food = any(o.replace("_", " ") in FOOD for o in objects)
    doing = {"cutting": "cutting vegetables" if food else "cutting food", "mixing": "mixing in a bowl",
             "cooking": "cooking"}[first]  # fmt: skip
    return f"The person is {doing} and preparing food."


def fmt_duration(seconds: float) -> str:
    s = max(0, round(seconds))
    if s < 60:
        return f"{s} s"
    m, s = divmod(s, 60)
    return f"{m} min {s} s" if s else f"{m} min"


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def summarize(
    events: list[dict[str, Any]],
    fps: float,
    n_frames: int,
    specs: dict[str, dict[str, Any]],
    strings: Strings,
    objects: list[str] | None = None,
    task: dict[str, Any] | None = None,
    synthetic: bool = False,
    relations: list[str] | None = None,
    flow_min_s: float = 2.0,
    flow_ignore: tuple[str, ...] = (IDLE, UNCLEAR, "picking_up_object", "placing_object"),
) -> dict[str, Any]:
    """Returns ``{"text": paragraph, "sequence": [...], "objects": [...], "idle_s", "unclear_s"}``."""
    fps = fps or 15.0
    objects = list(objects or [])
    seen = set(objects)

    def secs(e: dict[str, Any]) -> float:
        return (e["end_frame"] - e["start_frame"] + 1) / fps

    def phrase(e: dict[str, Any]) -> str:
        spec = specs.get(e["activity_label"], {})
        held = next((o.replace("_", " ") for o in e.get("objects") or [] if o in seen), "")
        if held and "{object}" in spec.get("summary", ""):
            return spec["summary"].format(object=held)
        return spec.get("summary_generic") or spec.get("summary") or e["activity_label"].replace("_", " ")

    sequence: list[list[Any]] = []  # [phrase, times]
    for e in events:
        if e["activity_label"] in (IDLE, UNCLEAR):
            continue
        p = phrase(e)
        if sequence and sequence[-1][0] == p:
            sequence[-1][1] += 1
        else:
            sequence.append([p, 1])
    # activity flow (requirement 7): the main activities in order, e.g. cutting -> mixing -> cooking;
    # object handling and segments shorter than flow_min_s are left out
    flow: list[str] = []
    for e in events:
        label = e["activity_label"]
        if label in flow_ignore or secs(e) < flow_min_s:
            continue
        name = label.replace("_", " ")
        if not flow or flow[-1] != name:
            flow.append(name)
    idle_s = sum(secs(e) for e in events if e["activity_label"] == IDLE)
    unclear = [e for e in events if e["activity_label"] == UNCLEAR]
    unclear_s = sum(secs(e) for e in unclear)

    parts = [strings.get("summary_intro", duration=fmt_duration(n_frames / fps))]
    if synthetic:
        parts.append(strings.get("summary_synthetic"))
    scene = scene_sentence(events, fps, objects, flow_min_s)
    if scene:
        parts.append(scene)
    if sequence:
        items = [p if n == 1 else strings.get("summary_repeat", activity=p, n=n) for p, n in sequence]
        if len(items) > 1:
            items = [items[0], *(strings.get("summary_then", activity=i) for i in items[1:])]
        parts.append(strings.get("summary_sequence", sequence=", ".join(items)))
    else:
        parts.append(strings.get("summary_no_activity"))
    parts.append(
        strings.get("summary_objects", objects=_join([o.replace("_", " ") for o in objects]))
        if objects
        else strings.get("summary_no_objects")
    )
    if len(flow) >= 2:
        parts.append(strings.get("summary_flow", flow=" → ".join(flow)))
    if relations:
        parts.append(strings.get("summary_relations", relations=_join(relations)))
    if idle_s:
        parts.append(strings.get("summary_idle", duration=fmt_duration(idle_s)))
    if unclear:
        hidden = sum("hands not visible" in (e.get("evidence") or []) for e in unclear)
        key = "summary_unclear_hidden" if hidden == len(unclear) else "summary_unclear"
        parts.append(strings.get(key, duration=fmt_duration(unclear_s)))
    if task:
        steps = task.get("steps") or []
        done = sum(s.get("status") in DONE for s in steps)
        parts.append(strings.get("summary_task", title=task.get("title", ""), done=done, total=len(steps)))
        missed = [s["title"] for s in steps if s.get("status") == "missed"]
        if missed:
            parts.append(strings.get("summary_task_missed", steps=_join(missed)))
    return {
        "text": " ".join(p for p in parts if p),
        "sequence": [{"activity": p, "times": n} for p, n in sequence],
        "objects": objects,
        "relations": list(relations or []),
        "flow": flow,
        "idle_s": round(idle_s, 1),
        "unclear_s": round(unclear_s, 1),
    }

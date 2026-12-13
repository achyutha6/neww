"""Scripted simulation of a person making tea at a table.

The simulator produces, per frame, the ground truth a perfect perception
system would output (object boxes with raw COCO-style labels, person box,
21-point hand landmarks, hand pose) plus the ground-truth activity and
task step. It is used to:

* render demo videos (``hbu.synthetic.renderer``),
* drive the pipeline in ``synthetic`` perception mode,
* build labelled training/evaluation data for the activity classifier and
  task state machine without any real video.

Variants: ``normal``, ``skip_step`` (no stirring), ``out_of_order`` (tea
added before pouring water), ``no_sugar`` (optional step left out) and
``rushed`` (kettle carried fast, exercising the safety rule).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hbu.schemas import BBox
from hbu.synthetic.hand_model import make_hand, pinch_point_offset

VARIANTS = ("normal", "skip_step", "out_of_order", "no_sugar", "rushed")

VARIANT_STEPS: dict[str, list[str]] = {
    "normal": ["pour", "add_tea", "add_sugar", "stir", "drink"],
    "skip_step": ["pour", "add_tea", "add_sugar", "drink"],
    "out_of_order": ["add_tea", "pour", "add_sugar", "stir", "drink"],
    "no_sugar": ["pour", "add_tea", "stir", "drink"],
    "rushed": ["pour", "add_tea", "add_sugar", "stir", "drink"],
}

PERSON_ID = 0


@dataclass
class SimObject:
    name: str  # scene identity, e.g. "kettle", "tea_caddy" (ground truth only)
    raw_label: str  # what a COCO detector would report, e.g. "bottle"
    track_id: int
    cx: float
    cy: float
    w: float
    h: float
    tilt: float = 0.0  # degrees, used for pouring
    vertical: bool = False  # spoon orientation when held

    def bbox(self) -> BBox:
        w, h = (self.h, self.w) if self.vertical else (self.w, self.h)
        if self.tilt:
            a = math.radians(abs(self.tilt))
            w, h = w * math.cos(a) + h * math.sin(a), w * math.sin(a) + h * math.cos(a)
        return BBox(self.cx - w / 2, self.cy - h / 2, self.cx + w / 2, self.cy + h / 2)


@dataclass
class SimFrame:
    frame_idx: int
    timestamp: float
    activity: str
    step: str | None
    objects: list[dict[str, Any]]
    persons: list[dict[str, Any]]
    hands: list[dict[str, Any]]
    render: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_idx": self.frame_idx,
            "timestamp": round(self.timestamp, 3),
            "activity": self.activity,
            "step": self.step,
            "objects": self.objects,
            "persons": self.persons,
            "hands": self.hands,
            "render": self.render,
        }


@dataclass
class Scenario:
    variant: str
    seed: int
    fps: float
    width: int
    height: int
    frames: list[SimFrame]
    step_segments: list[dict[str, Any]]  # ground-truth step spans + completion frames
    step_order: list[str]
    scenario: str = "tea"  # which simulated routine: "tea" | "medicine"

    def to_dict(self) -> dict[str, Any]:
        return {
            "meta": {
                "synthetic": True,
                "scenario": self.scenario,
                "variant": self.variant,
                "seed": self.seed,
                "fps": self.fps,
                "width": self.width,
                "height": self.height,
                "frame_count": len(self.frames),
                "step_order": self.step_order,
                "step_segments": self.step_segments,
            },
            "frames": [f.to_dict() for f in self.frames],
        }

    @property
    def activity_labels(self) -> list[str]:
        return [f.activity for f in self.frames]


def _ease(t: float) -> float:
    return 0.5 - 0.5 * math.cos(math.pi * min(max(t, 0.0), 1.0))


class _Builder:
    """Imperative script builder: each call appends frames.

    Subclasses change the scene through :meth:`_make_objects` and add their own actions.
    """

    def __init__(
        self,
        variant: str,
        seed: int,
        fps: float,
        width: int,
        height: int,
        randomize: bool,
        order: list[str] | None = None,
    ) -> None:
        self.variant = variant
        self.order = list(order) if order is not None else list(VARIANT_STEPS[variant])
        self.seed = seed
        self.fps = fps
        self.W, self.H = width, height
        self.rng = np.random.default_rng(seed)
        r = self.rng if randomize else None
        self._layout_rng = r
        self.randomize = randomize
        sx, sy = width / 640.0, height / 480.0
        self.sx, self.sy = sx, sy
        jit = self._jit

        self.time_scale = float(r.uniform(0.8, 1.25)) if r is not None else 1.0
        self.palm = 28.0 * min(sx, sy) * (float(r.uniform(0.9, 1.1)) if r is not None else 1.0)
        self.table_y = 300 * sy
        self.objects: dict[str, SimObject] = self._make_objects()
        self.table = SimObject("table", "dining table", 6, 320 * sx, 390 * sy, 640 * sx, 180 * sy)
        self.homes = {k: (o.cx, o.cy) for k, o in self.objects.items()}
        self.head = (jit(350, 10) * sx, 80 * sy)
        self.head_r = 45 * min(sx, sy)
        self.shoulder = (self.head[0] + 60 * sx, 175 * sy)
        self.rest_pos = (jit(420, 10) * sx, jit(335, 5) * sy)
        self.hand = np.array(self.rest_pos, dtype=float)
        self.angle = -20.0
        self.pose = "open"
        self.held: str | None = None
        self.grip = np.zeros(2)
        self.cup_fill = 0.0
        self.cup_tea = 0.0
        self.sugar_added = False
        self.pill_in_hand = False
        self.pour_source = "kettle"
        self.frames: list[SimFrame] = []
        self.step_segments: list[dict[str, Any]] = []
        self.stir_radius = float(r.uniform(7, 13)) * sx if r is not None else 10.0 * sx
        self.stir_period = float(r.uniform(0.5, 0.9)) if r is not None else 0.7
        self.speed_noise = r

    def _jit(self, v: float, amount: float) -> float:
        r = self._layout_rng
        return v + (float(r.uniform(-amount, amount)) if r is not None else 0.0)

    def _make_objects(self) -> dict[str, SimObject]:
        jit, sx, sy = self._jit, self.sx, self.sy
        return {
            "kettle": SimObject("kettle", "bottle", 1, jit(110, 15) * sx, jit(270, 6) * sy, 70 * sx, 90 * sy),
            "cup": SimObject("cup", "cup", 2, jit(320, 15) * sx, jit(330, 6) * sy, 44 * sx, 48 * sy),
            "spoon": SimObject("spoon", "spoon", 3, jit(470, 10) * sx, jit(356, 4) * sy, 50 * sx, 12 * sy),
            "tea_caddy": SimObject("tea_caddy", "bowl", 4, jit(525, 8) * sx, jit(322, 4) * sy, 54 * sx, 40 * sy),
            "sugar_bowl": SimObject("sugar_bowl", "bowl", 5, jit(590, 6) * sx, jit(328, 4) * sy, 56 * sx, 36 * sy),
        }

    # ------------------------------------------------------------------ helpers
    def n(self, seconds: float) -> int:
        return max(1, int(round(seconds * self.time_scale * self.fps)))

    def _person_box(self) -> BBox:
        hx, hy = self.head
        body = BBox(hx - 120 * self.sx, hy - self.head_r - 5, hx + 120 * self.sx, self.H)
        hand_box = BBox(
            self.hand[0] - 2 * self.palm,
            self.hand[1] - 2 * self.palm,
            self.hand[0] + 2 * self.palm,
            self.hand[1] + 2 * self.palm,
        )
        return BBox(min(body.x1, hand_box.x1), min(body.y1, hand_box.y1), max(body.x2, hand_box.x2), body.y2)

    def _snapshot(self, activity: str, step: str | None) -> None:
        idx = len(self.frames)
        if self.held:
            o = self.objects[self.held]
            o.cx, o.cy = (self.hand + self.grip).tolist()
        lm = make_hand(tuple(self.hand), self.pose, self.palm, self.angle, "right")
        objs = [
            {
                "track_id": o.track_id,
                "raw_label": o.raw_label,
                "identity": o.name,
                "bbox": [round(v, 1) for v in o.bbox().to_list()],
            }
            for o in [*self.objects.values(), self.table]
        ]
        self.frames.append(
            SimFrame(
                frame_idx=idx,
                timestamp=idx / self.fps,
                activity=activity,
                step=step,
                objects=objs,
                persons=[{"track_id": PERSON_ID, "bbox": self._person_box().to_list()}],
                hands=[
                    {"side": "right", "person_id": PERSON_ID, "pose": self.pose, "landmarks": np.round(lm, 1).tolist()}
                ],
                render={
                    "head": [round(self.head[0], 1), round(self.head[1], 1), round(self.head_r, 1)],
                    "shoulder": [round(v, 1) for v in self.shoulder],
                    "cup_fill": round(self.cup_fill, 3),
                    "cup_tea": round(self.cup_tea, 3),
                    "tilts": {k: o.tilt for k, o in self.objects.items() if o.tilt},
                    "spoon_vertical": "spoon" in self.objects and self.objects["spoon"].vertical,
                    "pouring": activity == "pouring",
                    "pour_source": self.pour_source,
                    "pill": self.pill_in_hand,
                },
            )
        )

    def move(
        self, target: tuple[float, float], seconds: float, activity: str, step: str | None, speed: float = 1.0
    ) -> None:
        start = self.hand.copy()
        end = np.asarray(target, dtype=float)
        frames = max(1, int(round(self.n(seconds) / speed)))
        for i in range(1, frames + 1):
            self.hand = start + (end - start) * _ease(i / frames)
            self._snapshot(activity, step)

    def wait(self, seconds: float, activity: str, step: str | None, tremor: float = 0.6) -> None:
        base = self.hand.copy()
        for _ in range(self.n(seconds)):
            noise = self.rng.normal(0, tremor, 2) if tremor else 0.0
            self.hand = base + noise
            self._snapshot(activity, step)
        self.hand = base

    def grasp(self, name: str, pose: str) -> None:
        self.pose = pose
        self.held = name
        o = self.objects[name]
        self.grip = np.array([o.cx, o.cy]) - self.hand

    def release(self) -> None:
        self.held = None
        self.pose = "open"

    def grip_point(self, name: str) -> tuple[float, float]:
        """Where the palm center goes to grasp ``name`` (right side of the object)."""
        o = self.objects[name]
        b = o.bbox()
        return (b.x2 + 0.15 * self.palm, o.cy)

    # ------------------------------------------------------------------ actions
    def rest(self, seconds: float) -> None:
        self.angle, self.pose = -20.0, "open"
        self.move(self.rest_pos, 0.8, "idle", None)
        self.wait(seconds, "idle", None)

    def _pick(self, name: str, pose: str, step: str, angle: float) -> None:
        self.angle = angle
        self.move(self.grip_point(name), 0.9, "picking_up_object", step)
        self.wait(0.3, "picking_up_object", step, tremor=0.3)
        self.grasp(name, pose)

    def _place(self, name: str, step: str | None, speed: float = 1.0) -> None:
        hx, hy = self.homes[name]
        o = self.objects[name]
        o.tilt = 0.0
        target = (hx - self.grip[0], hy - self.grip[1] - 12 * self.sy)
        self.move(target, 1.0, "placing_object", step, speed)
        self.move((hx - self.grip[0], hy - self.grip[1]), 0.4, "placing_object", step)
        o.cx, o.cy = hx, hy
        self.release()
        self.wait(0.3, "placing_object", step, tremor=0.3)

    def pour(self, speed: float = 1.0, source: str = "kettle", step: str = "pour") -> None:
        start = len(self.frames)
        self.pour_source = source
        self._pick(source, "fist", step, -90.0)
        k, c = self.objects[source], self.objects["cup"]
        self.move((self.hand[0], self.hand[1] - 40 * self.sy), 0.6, "picking_up_object", step, speed)
        # Hand position that puts the kettle center up and to the right of the cup.
        target = (c.cx + 50 * self.sx - self.grip[0], c.cy - 85 * self.sy - self.grip[1])
        self.move(target, 1.2, "picking_up_object", step, speed)
        pour_frames = self.n(3.0)
        base = self.hand.copy()
        for i in range(pour_frames):
            k.tilt = -35.0 * _ease(min(1.0, i / 6))
            self.cup_fill = min(1.0, (i + 1) / pour_frames)
            self.hand = base + self.rng.normal(0, 0.5, 2)
            self._snapshot("pouring", step)
        self.hand = base
        done_at = len(self.frames) - 1
        k.tilt = 0.0
        self._place(source, step, speed)
        self.step_segments.append(
            {"step": step, "start": start, "end": len(self.frames) - 1, "complete_frame": done_at}
        )

    def add_from(self, container: str, step: str) -> None:
        start = len(self.frames)
        spoon, cup, cont = self.objects["spoon"], self.objects["cup"], self.objects[container]
        # Reach the spoon's right end with fingers pointing down, pinch it.
        self.angle = 180.0
        pinch = pinch_point_offset(self.palm)
        sb = spoon.bbox()
        self.move((sb.x2 - 8 * self.sx, spoon.cy - pinch), 0.9, "picking_up_object", step)
        self.wait(0.3, "picking_up_object", step, tremor=0.3)
        self.pose = "pinch"
        spoon.vertical = True
        spoon.cx, spoon.cy = self.hand[0], self.hand[1] + pinch + spoon.w / 2 - 6 * self.sy
        self.grasp("spoon", "pinch")
        self.move((self.hand[0], self.hand[1] - 30 * self.sy), 0.4, "picking_up_object", step)
        # Scoop from the container.
        dip_y = cont.cy - spoon.w / 2 - pinch - 2 * self.sy
        self.move((cont.cx, dip_y - 25 * self.sy), 0.9, "adding_ingredient", step)
        self.move((cont.cx, dip_y), 0.4, "adding_ingredient", step)
        self.move((cont.cx, dip_y - 25 * self.sy), 0.4, "adding_ingredient", step)
        # Carry to the cup and tip in.
        cup_y = cup.cy - spoon.w / 2 - pinch - 4 * self.sy
        self.move((cup.cx, cup_y - 20 * self.sy), 1.0, "adding_ingredient", step)
        self.move((cup.cx, cup_y), 0.4, "adding_ingredient", step)
        self.wait(0.6, "adding_ingredient", step)
        if container == "tea_caddy":
            self.cup_tea = 1.0
        else:
            self.sugar_added = True
        done_at = len(self.frames) - 1
        self.step_segments.append({"step": step, "start": start, "end": done_at, "complete_frame": done_at})
        self._park_spoon_if_last(step)

    def _park_spoon_if_last(self, step: str) -> None:
        """Put the spoon back unless the next scripted step reuses it right away."""
        nxt = self._next_step(step)
        if nxt in ("add_tea", "add_sugar", "stir"):
            self.move((self.hand[0], self.hand[1] - 20 * self.sy), 0.4, "idle", None)
            return
        self._put_spoon_back()

    def _put_spoon_back(self) -> None:
        spoon = self.objects["spoon"]
        hx, hy = self.homes["spoon"]
        pinch = pinch_point_offset(self.palm)
        self.move((hx + spoon.w / 2 - 8 * self.sx, hy - pinch - 18 * self.sy), 1.0, "placing_object", None)
        self.release()
        spoon.vertical = False
        spoon.cx, spoon.cy = hx, hy
        self.wait(0.3, "placing_object", None, tremor=0.3)
        self.rest(0.6)

    def stir(self) -> None:
        step = "stir"
        start = len(self.frames)
        spoon, cup = self.objects["spoon"], self.objects["cup"]
        pinch = pinch_point_offset(self.palm)
        if self.held != "spoon":
            self.angle = 180.0
            sb = spoon.bbox()
            self.move((sb.x2 - 8 * self.sx, spoon.cy - pinch), 0.9, "picking_up_object", step)
            self.pose = "pinch"
            spoon.vertical = True
            spoon.cx, spoon.cy = self.hand[0], self.hand[1] + pinch + spoon.w / 2 - 6 * self.sy
            self.grasp("spoon", "pinch")
        center = np.array([cup.cx, cup.cy - spoon.w / 2 - pinch - 4 * self.sy])
        self.move(tuple(center + [self.stir_radius, 0]), 0.8, "stirring", step)
        frames = self.n(4.0)
        omega = 2 * math.pi / (self.stir_period * self.fps)
        for i in range(frames):
            phase = omega * i
            self.hand = center + self.stir_radius * np.array([math.cos(phase), 0.45 * math.sin(phase)])
            self._snapshot("stirring", step)
        done_at = len(self.frames) - 1
        self.step_segments.append({"step": step, "start": start, "end": done_at, "complete_frame": done_at})
        self._put_spoon_back()

    def drink(self) -> None:
        step = "drink"
        start = len(self.frames)
        self._pick("cup", "fist", step, -90.0)
        mouth = (self.head[0] + 5 * self.sx, self.head[1] + 38 * self.sy)
        self.move((mouth[0] - self.grip[0], mouth[1] - self.grip[1]), 1.3, "picking_up_object", step)
        self.wait(2.2, "drinking", step, tremor=0.8)
        done_at = len(self.frames) - 1
        self.cup_fill = max(0.3, self.cup_fill - 0.4)
        self._place("cup", step)
        self.step_segments.append(
            {"step": step, "start": start, "end": len(self.frames) - 1, "complete_frame": done_at}
        )

    def _next_step(self, step: str) -> str | None:
        i = self.order.index(step)
        return self.order[i + 1] if i + 1 < len(self.order) else None


def generate_tea_scenario(
    variant: str = "normal",
    seed: int = 0,
    fps: float = 15.0,
    width: int = 640,
    height: int = 480,
    randomize: bool = False,
) -> Scenario:
    """Simulate one tea-making session; see the module docstring for variants."""
    if variant not in VARIANT_STEPS:
        raise ValueError(f"Unknown variant {variant!r}; choose from {VARIANTS}")
    b = _Builder(variant, seed, fps, width, height, randomize)
    b.rest(1.2)
    for step in VARIANT_STEPS[variant]:
        if step == "pour":
            b.pour(speed=4.0 if variant == "rushed" else 1.0)
            b.rest(0.6)
        elif step == "add_tea":
            b.add_from("tea_caddy", step)
        elif step == "add_sugar":
            b.add_from("sugar_bowl", step)
        elif step == "stir":
            b.stir()
        elif step == "drink":
            b.drink()
            b.rest(1.5)
    return Scenario(
        variant=variant,
        seed=seed,
        fps=fps,
        width=width,
        height=height,
        frames=b.frames,
        step_segments=b.step_segments,
        step_order=list(VARIANT_STEPS[variant]),
    )


def scenario_from_dict(data: dict[str, Any]) -> Scenario:
    meta = data["meta"]
    frames = [
        SimFrame(
            **{k: f[k] for k in ("frame_idx", "timestamp", "activity", "step", "objects", "persons", "hands")},
            render=f.get("render", {}),
        )
        for f in data["frames"]
    ]
    return Scenario(
        variant=meta["variant"],
        seed=meta["seed"],
        fps=meta["fps"],
        width=meta["width"],
        height=meta["height"],
        frames=frames,
        step_segments=meta["step_segments"],
        step_order=meta["step_order"],
        scenario=meta.get("scenario", "tea"),
    )

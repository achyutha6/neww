"""Scripted simulation of a person taking medicine with a glass of water.

Same simulator as the tea scene (:mod:`hbu.synthetic.tea_scenario`), with a different
table: a water jug, a glass and a pill bottle. The raw labels are what a COCO detector
would report (jug -> "vase", pill bottle -> "bottle"); the ``take_medicine_reminder``
routine maps them to ``jug`` and ``pill_bottle`` through its ``object_overrides``.

Variants: ``normal`` (pour water, take a pill, drink), ``forgot_pill`` (drinks without
taking the pill) and ``double_dose`` (takes a second pill, exercising the repeat alert).
"""

from __future__ import annotations

from hbu.synthetic.hand_model import pinch_point_offset
from hbu.synthetic.tea_scenario import Scenario, SimObject, _Builder

MEDICINE_TASK = "take_medicine_reminder"
MEDICINE_VARIANTS = ("normal", "forgot_pill", "double_dose")

MEDICINE_STEPS: dict[str, list[str]] = {
    "normal": ["pour_water", "take_pill", "drink"],
    "forgot_pill": ["pour_water", "drink"],
    "double_dose": ["pour_water", "take_pill", "take_pill", "drink"],
}


class _MedicineBuilder(_Builder):
    def _make_objects(self) -> dict[str, SimObject]:
        jit, sx, sy = self._jit, self.sx, self.sy
        return {
            "jug": SimObject("jug", "vase", 1, jit(110, 15) * sx, jit(272, 6) * sy, 58 * sx, 84 * sy),
            "cup": SimObject("cup", "cup", 2, jit(320, 15) * sx, jit(330, 6) * sy, 40 * sx, 50 * sy),
            "pill_bottle": SimObject("pill_bottle", "bottle", 3, jit(530, 12) * sx, jit(318, 4) * sy, 30 * sx, 46 * sy),
        }

    def take_pill(self, repeat: bool = False) -> None:
        """Pinch a pill out of the open bottle and bring it to the mouth."""
        step = "take_pill"
        start = len(self.frames)
        bottle = self.objects["pill_bottle"]
        pinch = pinch_point_offset(self.palm)
        self.angle = 180.0  # fingers pointing down into the bottle
        self.move((bottle.cx, bottle.bbox().y1 - pinch + 6 * self.sy), 0.9, "picking_up_object", step)
        self.pose = "pinch"
        self.wait(0.4, "picking_up_object", step, tremor=0.3)
        self.pill_in_hand = True
        self.move((self.hand[0], self.hand[1] - 40 * self.sy), 0.5, "picking_up_object", step)
        self.angle = -90.0  # fingertips toward the lips
        mouth = (self.head[0] + 5 * self.sx, self.head[1] + 30 * self.sy)
        self.move((mouth[0] + pinch, mouth[1]), 1.1, "taking_pill", step)
        self.wait(0.9, "taking_pill", step, tremor=0.5)
        self.pill_in_hand = False
        done_at = len(self.frames) - 1
        segment = {"step": step, "start": start, "end": done_at, "complete_frame": done_at}
        if repeat:
            segment["repeat"] = True
        self.step_segments.append(segment)


def generate_medicine_scenario(
    variant: str = "normal",
    seed: int = 0,
    fps: float = 15.0,
    width: int = 640,
    height: int = 480,
    randomize: bool = False,
) -> Scenario:
    """Simulate one medicine-taking session; see the module docstring for variants."""
    if variant not in MEDICINE_STEPS:
        raise ValueError(f"Unknown variant {variant!r}; choose from {MEDICINE_VARIANTS}")
    order = MEDICINE_STEPS[variant]
    b = _MedicineBuilder(variant, seed, fps, width, height, randomize, order=order)
    b.rest(1.2)
    pills = 0
    for step in order:
        if step == "pour_water":
            b.pour(source="jug", step="pour_water")
            b.rest(0.6)
        elif step == "take_pill":
            b.take_pill(repeat=pills > 0)
            pills += 1
            b.rest(0.8)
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
        step_order=list(order),
        scenario="medicine",
    )

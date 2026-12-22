"""Scripted simulation of food preparation (SYNTHETIC, Step 15).

Same simulator as the tea scene (:mod:`hbu.synthetic.tea_scenario`) with a kitchen layout: a
knife, a cutting board with a carrot, a bowl, a cup and a pan on a cooker. The person cuts the
carrot (fast up-and-down knife strokes), mixes in the bowl (circular spoon movements), stirs the
cup and cooks (stirs in the pan): the activity flow "cutting -> mixing -> stirring -> cooking".

The detector labels follow what the models would report: knife, carrot, bowl, cup, spoon and oven
are COCO classes; "cutting board" and "pan" only come from the optional YOLO-World detector.
This scene checks the PROPOSED rule definitions; it is not evidence of accuracy on real video.
"""

from __future__ import annotations

import math

import numpy as np

from hbu.synthetic.hand_model import pinch_point_offset
from hbu.synthetic.tea_scenario import Scenario, SimObject, _Builder

COOK_STEPS = ["cut", "mix", "stir", "cook"]
FLOW = ["cutting", "mixing", "stirring", "cooking"]


class _CookBuilder(_Builder):
    def _make_objects(self) -> dict[str, SimObject]:
        jit, sx, sy = self._jit, self.sx, self.sy
        return {
            "board": SimObject(
                "cutting_board", "cutting board", 11, jit(150, 8) * sx, jit(352, 3) * sy, 150 * sx, 22 * sy
            ),
            "carrot": SimObject("carrot", "carrot", 12, jit(140, 8) * sx, jit(332, 3) * sy, 70 * sx, 16 * sy),
            "knife": SimObject("knife", "knife", 13, jit(250, 8) * sx, jit(356, 3) * sy, 60 * sx, 10 * sy),
            "bowl": SimObject("bowl", "bowl", 14, jit(330, 8) * sx, jit(332, 3) * sy, 80 * sx, 40 * sy),
            "cup": SimObject("cup", "cup", 2, jit(430, 8) * sx, jit(330, 3) * sy, 44 * sx, 48 * sy),
            "spoon": SimObject("spoon", "spoon", 3, jit(490, 8) * sx, jit(356, 3) * sy, 50 * sx, 12 * sy),
            "pan": SimObject("pan", "pan", 15, jit(570, 6) * sx, jit(330, 3) * sy, 90 * sx, 30 * sy),
            "cooker": SimObject("cooker", "oven", 16, jit(570, 6) * sx, jit(360, 3) * sy, 120 * sx, 40 * sy),
        }

    def _segment(self, step: str, start: int) -> None:
        done_at = len(self.frames) - 1
        self.step_segments.append({"step": step, "start": start, "end": done_at, "complete_frame": done_at})

    def cut(self, seconds: float = 4.0) -> None:
        """Knife held over the carrot on the board, fast up-and-down strokes (about 2.5 per second)."""
        step, start = "cut", len(self.frames)
        self._pick("knife", "fist", step, -90.0)
        carrot = self.objects["carrot"]
        above = (carrot.cx + 10 * self.sx - self.grip[0], carrot.cy - 22 * self.sy - self.grip[1])
        self.move(above, 1.0, "cutting", step)
        base = self.hand.copy()
        for i in range(self.n(seconds)):
            phase = 2 * math.pi * 2.5 * i / self.fps
            self.hand = base + [0.0, 9.0 * self.sy * (1 - math.cos(phase))] + self.rng.normal(0, 0.4, 2)
            self._snapshot("cutting", step)
        self.hand = base
        self._place("knife", step)
        self._segment(step, start)

    def _spoon_in(self, container: str, activity: str, step: str, radius: float, period: float, seconds: float) -> None:
        spoon, c = self.objects["spoon"], self.objects[container]
        pinch = pinch_point_offset(self.palm)
        if self.held != "spoon":
            self.angle = 180.0
            sb = spoon.bbox()
            self.move((sb.x2 - 8 * self.sx, spoon.cy - pinch), 0.9, "picking_up_object", step)
            self.pose = "pinch"
            spoon.vertical = True
            spoon.cx, spoon.cy = self.hand[0], self.hand[1] + pinch + spoon.w / 2 - 6 * self.sy
            self.grasp("spoon", "pinch")
        center = np.array([c.cx, c.cy - spoon.w / 2 - pinch - 4 * self.sy])
        self.move(tuple(center + [radius, 0]), 0.8, activity, step)
        omega = 2 * math.pi / (period * self.fps)
        for i in range(self.n(seconds)):
            phase = omega * i
            self.hand = center + radius * np.array([math.cos(phase), 0.45 * math.sin(phase)])
            self._snapshot(activity, step)

    def mix(self) -> None:
        step, start = "mix", len(self.frames)
        self._spoon_in("bowl", "mixing", step, 18.0 * self.sx, 0.8, 4.0)
        self._segment(step, start)

    def stir_cup(self) -> None:
        step, start = "stir", len(self.frames)
        self._spoon_in("cup", "stirring", step, self.stir_radius, self.stir_period, 4.0)
        self._segment(step, start)

    def cook(self) -> None:
        step, start = "cook", len(self.frames)
        self._spoon_in("pan", "cooking", step, 22.0 * self.sx, 1.0, 5.0)
        self._segment(step, start)
        self._place("spoon", step)
        self.objects["spoon"].vertical = False


def generate_cooking_scenario(
    variant: str = "normal",
    seed: int = 0,
    fps: float = 15.0,
    width: int = 640,
    height: int = 480,
    randomize: bool = False,
) -> Scenario:
    """Simulate one food-preparation session: cut, mix, stir, cook (SYNTHETIC)."""
    b = _CookBuilder(variant, seed, fps, width, height, randomize, order=list(COOK_STEPS))
    b.rest(1.2)
    b.cut()
    b.mix()
    b.stir_cup()
    b.cook()
    b.rest(2.0)
    return Scenario(
        variant=variant,
        seed=seed,
        fps=fps,
        width=width,
        height=height,
        frames=b.frames,
        step_segments=b.step_segments,
        step_order=list(COOK_STEPS),
        scenario="cooking",
    )

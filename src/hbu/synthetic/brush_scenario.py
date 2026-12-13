"""Scripted simulation of a person brushing their teeth (SYNTHETIC).

Same simulator as the tea scene (:mod:`hbu.synthetic.tea_scenario`) with a different shelf:
a toothbrush and a rinsing cup. ``toothbrush`` is a COCO class, so a standard detector can
see it (unlike a kettle or a pill bottle). Brushing is simulated as the toothbrush held at
the mouth with a fast back-and-forth hand motion; the simulated brushing is short (a few
seconds), not the two minutes the routine asks for.

Variants: ``normal`` (pick up the toothbrush, brush, put it back) and ``skip_brush`` (picks
the toothbrush up and puts it back without brushing: a skipped step).
"""

from __future__ import annotations

import math

from hbu.synthetic.tea_scenario import Scenario, SimObject, _Builder

BRUSH_TASK = "brush_teeth"
BRUSH_VARIANTS = ("normal", "skip_brush")

BRUSH_STEPS: dict[str, list[str]] = {
    "normal": ["take_brush", "brush", "put_back"],
    "skip_brush": ["take_brush", "put_back"],
}


class _BrushBuilder(_Builder):
    def _make_objects(self) -> dict[str, SimObject]:
        jit, sx, sy = self._jit, self.sx, self.sy
        return {
            "cup": SimObject("cup", "cup", 2, jit(230, 15) * sx, jit(330, 6) * sy, 40 * sx, 50 * sy),
            "toothbrush": SimObject(
                "toothbrush", "toothbrush", 7, jit(470, 12) * sx, jit(350, 4) * sy, 70 * sx, 10 * sy
            ),
        }

    def take_brush(self) -> None:
        step = "take_brush"
        start = len(self.frames)
        self._pick("toothbrush", "fist", step, -90.0)
        self.move((self.hand[0], self.hand[1] - 50 * self.sy), 0.7, "picking_up_object", step)
        done_at = len(self.frames) - 1
        self.step_segments.append({"step": step, "start": start, "end": done_at, "complete_frame": done_at})

    def brush(self, seconds: float = 6.0) -> None:
        """Toothbrush at the mouth, fast horizontal back-and-forth (about 3 strokes per second)."""
        step = "brush"
        start = len(self.frames)
        mouth = (self.head[0] + 5 * self.sx, self.head[1] + 30 * self.sy)
        target = (mouth[0] - self.grip[0], mouth[1] - self.grip[1])
        self.move(target, 1.1, "brushing_teeth", step)
        base = self.hand.copy()
        frames = self.n(seconds)
        amp = 11.0 * self.sx
        for i in range(frames):
            phase = 2 * math.pi * 3.0 * i / self.fps
            self.hand = base + [amp * math.sin(phase), 0.0] + self.rng.normal(0, 0.4, 2)
            self._snapshot("brushing_teeth", step)
        self.hand = base
        done_at = len(self.frames) - 1
        self.step_segments.append({"step": step, "start": start, "end": done_at, "complete_frame": done_at})

    def put_back(self) -> None:
        step = "put_back"
        start = len(self.frames)
        self._place("toothbrush", step)
        done_at = len(self.frames) - 1
        self.step_segments.append({"step": step, "start": start, "end": done_at, "complete_frame": done_at})


def generate_brush_scenario(
    variant: str = "normal",
    seed: int = 0,
    fps: float = 15.0,
    width: int = 640,
    height: int = 480,
    randomize: bool = False,
) -> Scenario:
    """Simulate one tooth-brushing session; see the module docstring for variants."""
    if variant not in BRUSH_STEPS:
        raise ValueError(f"Unknown variant {variant!r}; choose from {BRUSH_VARIANTS}")
    order = BRUSH_STEPS[variant]
    b = _BrushBuilder(variant, seed, fps, width, height, randomize, order=order)
    b.rest(1.2)
    for step in order:
        if step == "take_brush":
            b.take_brush()
        elif step == "brush":
            b.brush()
        elif step == "put_back":
            b.put_back()
            b.rest(4.0)  # the person stays in view: the closing message comes after the feedback cooldown
    return Scenario(
        variant=variant,
        seed=seed,
        fps=fps,
        width=width,
        height=height,
        frames=b.frames,
        step_segments=b.step_segments,
        step_order=list(order),
        scenario="brush",
    )

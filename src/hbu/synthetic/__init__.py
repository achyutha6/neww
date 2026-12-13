"""Synthetic scene simulators (tea making, taking medicine, brushing teeth): ground truth + renderer."""

from __future__ import annotations

from typing import Any

from hbu.synthetic.brush_scenario import BRUSH_TASK, BRUSH_VARIANTS, generate_brush_scenario
from hbu.synthetic.medicine_scenario import MEDICINE_TASK, MEDICINE_VARIANTS, generate_medicine_scenario
from hbu.synthetic.tea_scenario import VARIANTS, Scenario, generate_tea_scenario, scenario_from_dict

# scenario name -> (task routine it demonstrates, variants, generator)
SCENARIOS: dict[str, tuple[str, tuple[str, ...], Any]] = {
    "tea": ("make_tea", VARIANTS, generate_tea_scenario),
    "medicine": (MEDICINE_TASK, MEDICINE_VARIANTS, generate_medicine_scenario),
    "brush": (BRUSH_TASK, BRUSH_VARIANTS, generate_brush_scenario),
}


def generate_scenario(scenario: str, variant: str, **kwargs: Any) -> Scenario:
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}; choose from {list(SCENARIOS)}")
    return SCENARIOS[scenario][2](variant, **kwargs)


def scenario_task(scenario: str) -> str:
    """The task routine a simulated scenario demonstrates (e.g. medicine -> take_medicine_reminder)."""
    return SCENARIOS[scenario][0]


def sample_names() -> list[str]:
    """All bundled sample videos, e.g. ``tea_normal``, ``medicine_double_dose``."""
    return [f"{s}_{v}" for s, (_, variants, _) in SCENARIOS.items() for v in variants]


def split_sample(name: str) -> tuple[str, str]:
    """``medicine_double_dose`` -> ``("medicine", "double_dose")``; a bare variant means tea."""
    scenario, _, variant = name.partition("_")
    if scenario in SCENARIOS and variant in SCENARIOS[scenario][1]:
        return scenario, variant
    if name in VARIANTS:
        return "tea", name
    raise ValueError(f"Unknown sample {name!r}; choose from {sample_names()}")


__all__ = [
    "BRUSH_VARIANTS",
    "MEDICINE_VARIANTS",
    "SCENARIOS",
    "VARIANTS",
    "Scenario",
    "generate_brush_scenario",
    "generate_medicine_scenario",
    "generate_scenario",
    "generate_tea_scenario",
    "sample_names",
    "scenario_from_dict",
    "scenario_task",
    "split_sample",
]

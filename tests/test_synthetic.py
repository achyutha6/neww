import numpy as np
import pytest

from hbu.synthetic import VARIANTS, generate_tea_scenario, scenario_from_dict
from hbu.synthetic.renderer import render_frame


@pytest.mark.parametrize("variant", VARIANTS)
def test_variants_have_expected_steps(variant):
    sc = generate_tea_scenario(variant, fps=15)
    steps = [s["step"] for s in sc.step_segments]
    assert steps == sc.step_order
    assert len(sc.frames) > 200
    labels = set(sc.activity_labels)
    assert {"idle", "picking_up_object", "placing_object"} <= labels
    if "stir" in steps:
        assert "stirring" in labels
    else:
        assert "stirring" not in labels


def test_out_of_order_puts_tea_first():
    sc = generate_tea_scenario("out_of_order")
    assert sc.step_order[0] == "add_tea"
    first = sc.step_segments[0]
    assert first["step"] == "add_tea" and first["complete_frame"] < sc.step_segments[1]["complete_frame"]


def test_randomisation_is_seeded_and_varies():
    a = generate_tea_scenario("normal", seed=1, randomize=True)
    b = generate_tea_scenario("normal", seed=1, randomize=True)
    c = generate_tea_scenario("normal", seed=2, randomize=True)
    assert a.to_dict() == b.to_dict()
    assert a.to_dict() != c.to_dict()


def test_held_object_moves_with_hand():
    sc = generate_tea_scenario("normal")
    pour = [f for f in sc.frames if f.activity == "pouring"]
    assert pour
    f = pour[len(pour) // 2]
    kettle = next(o for o in f.objects if o["identity"] == "kettle")
    cup = next(o for o in f.objects if o["identity"] == "cup")
    # kettle is above the cup and its bbox touches the hand's fingertips
    assert kettle["bbox"][3] < cup["bbox"][3]
    tips = np.asarray(f.hands[0]["landmarks"])[[8, 12], :2]
    x1, y1, x2, y2 = kettle["bbox"]
    assert any(x1 - 5 <= x <= x2 + 5 and y1 - 5 <= y <= y2 + 5 for x, y in tips)


def test_roundtrip_and_render():
    sc = generate_tea_scenario("no_sugar", fps=10)
    again = scenario_from_dict(sc.to_dict())
    assert len(again.frames) == len(sc.frames) and again.step_order == sc.step_order
    img = render_frame(sc.frames[50], sc.width, sc.height)
    assert img.shape == (480, 640, 3) and img.std() > 10

"""Take-medicine routine: simulator, label overrides, task tracking and the double-dose alert."""

import pytest

from hbu.assist.strings import Strings
from hbu.assist.task_guidance import TaskRoutine, TaskStateMachine
from hbu.config import HandsCfg
from hbu.factory import build_stages
from hbu.perception.hand_pose import make_hand_state
from hbu.perception.vocabulary import ObjectVocabulary, load_vocabulary
from hbu.pipeline import Pipeline
from hbu.schemas import ActivityEvent, BBox, FrameContext, Interaction, PersonState, Track
from hbu.synthetic import (
    MEDICINE_VARIANTS,
    generate_medicine_scenario,
    generate_scenario,
    sample_names,
    scenario_from_dict,
    split_sample,
)
from hbu.synthetic.hand_model import make_hand
from hbu.synthetic.medicine_scenario import MEDICINE_TASK
from hbu.synthetic.renderer import render_frame

FPS = 15


# ---------------------------------------------------------------------- simulator
@pytest.mark.parametrize("variant", MEDICINE_VARIANTS)
def test_medicine_variants(variant):
    sc = generate_medicine_scenario(variant, fps=FPS)
    assert sc.scenario == "medicine"
    assert [s["step"] for s in sc.step_segments] == sc.step_order
    labels = set(sc.activity_labels)
    assert {"pouring", "drinking", "idle"} <= labels
    assert ("taking_pill" in labels) == ("take_pill" in sc.step_order)
    raw = {o["identity"]: o["raw_label"] for o in sc.frames[0].objects}
    assert raw["pill_bottle"] == "bottle" and raw["jug"] == "vase"  # what COCO would report


def test_double_dose_marks_the_second_pill():
    sc = generate_medicine_scenario("double_dose")
    pills = [s for s in sc.step_segments if s["step"] == "take_pill"]
    assert len(pills) == 2 and not pills[0].get("repeat") and pills[1]["repeat"]


def test_medicine_roundtrip_render_and_sample_names():
    sc = generate_medicine_scenario("normal", seed=3, randomize=True)
    again = scenario_from_dict(sc.to_dict())
    assert again.scenario == "medicine" and again.step_order == sc.step_order
    pill_frame = next(f for f in sc.frames if f.activity == "taking_pill")
    img = render_frame(pill_frame, sc.width, sc.height)
    assert img.shape == (480, 640, 3) and img.std() > 10
    assert "medicine_double_dose" in sample_names() and "tea_normal" in sample_names()
    assert split_sample("medicine_forgot_pill") == ("medicine", "forgot_pill")
    assert split_sample("normal") == ("tea", "normal")
    assert generate_scenario("medicine", "normal").scenario == "medicine"
    with pytest.raises(ValueError):
        split_sample("medicine_unknown")


# ---------------------------------------------------------------------- vocabulary
def test_routine_label_overrides(cfg):
    plain = load_vocabulary(cfg, "")
    med = load_vocabulary(cfg, MEDICINE_TASK)
    assert plain.map("bottle") == "kettle" and plain.map("vase") == "kettle"
    assert med.map("bottle") == "pill_bottle" and med.map("vase") == "jug"
    assert med.map("cup") == "cup" and med.map("pill bottle") == "pill_bottle"
    # same objects -> same feature vector for every routine
    assert plain.object_names == med.object_names
    with pytest.raises(ValueError):
        ObjectVocabulary.from_file(cfg.path(cfg.vocabulary_file)).with_overrides({"bottle": "no_such_object"})


def test_spoken_label_has_no_underscores():
    assert Track(1, "pill_bottle", BBox(0, 0, 1, 1)).spoken_label == "pill bottle"


# ---------------------------------------------------------------------- state machine
@pytest.fixture
def machine(cfg):
    routine = TaskRoutine.from_file(cfg.path(cfg.assist.tasks_dir) / f"{MEDICINE_TASK}.yaml")
    return TaskStateMachine(routine, Strings(cfg.path(cfg.assist.strings_dir)), fps=FPS, confirm_frames=3)


def scene(frame, activity=None, start=None, holding=None):
    hand = make_hand_state(0, "right", make_hand((420, 335), "open", 28, -20), HandsCfg())
    hand.person_id = 1
    objs = [
        Track(1, "jug", BBox(80, 230, 140, 314), raw_label="vase"),
        Track(2, "cup", BBox(300, 305, 340, 355)),
        Track(3, "pill_bottle", BBox(515, 295, 545, 341), raw_label="bottle"),
    ]
    ctx = FrameContext(
        frame, frame / FPS, (640, 480), persons=[PersonState(1, BBox(230, 20, 470, 480), hands=[hand])], objects=objs
    )
    if holding is not None:
        ctx.interactions = [
            Interaction(1, "right", holding, objs[holding - 1].label, "holding", 0.9, 0, hand_key=hand.key)
        ]
    if activity:
        held = [objs[holding - 1].label] if holding else []
        ctx.activity = ActivityEvent(activity, 0.8, frame if start is None else start, frame, objects=held)
    return ctx


def action(start, activity, holding=None, n=4):
    return [scene(start + i, activity, start=start, holding=holding) for i in range(n)]


def feed(machine, frames):
    msgs = []
    for ctx in frames:
        msgs += machine.update(ctx)
    return msgs


def test_medicine_in_order(machine):
    msgs = feed(
        machine,
        action(0, "pouring", holding=1)
        + [scene(5)]
        + action(10, "taking_pill")
        + [scene(15)]
        + action(30, "drinking", holding=2)
        + [scene(35)],
    )
    assert {s.step_id: s.status for s in machine.status.steps} == dict.fromkeys(
        ("pour_water", "take_pill", "drink"), "done"
    )
    texts = [m.text for m in msgs]
    assert texts[0].startswith("Reminder: it is time for your medicine")
    assert any("Next: take one pill from the pill bottle." in t and "pill bottle is on your" in t for t in texts)
    assert texts[-1] == "Medicine taken. Well done." and not machine.status.issues


def test_forgotten_pill_is_reported_without_saying_it_was_taken(machine):
    msgs = feed(machine, action(0, "pouring", holding=1) + [scene(5)] + action(10, "drinking", holding=2) + [scene(15)])
    issue = machine.status.issues[0]
    assert issue["type"] == "missed" and issue["skipped"] == ["take_pill"]
    final = msgs[-1].text
    assert "skipped: taking the pill" in final and "Medicine taken" not in final


def test_second_dose_raises_a_safety_alert(machine):
    msgs = feed(machine, action(0, "taking_pill") + [scene(5)] + action(30, "taking_pill"))
    alerts = [m for m in msgs if m.category == "safety"]
    assert len(alerts) == 1 and alerts[0].priority == 3
    assert alerts[0].text.startswith("Stop: you already took your pill") and "seconds ago" in alerts[0].text
    assert machine.status.issues[-1]["type"] == "repeated"
    # the same repeated segment is reported once
    later = feed(machine, [scene(40, "taking_pill", start=30), scene(41)])
    assert not [m for m in later if m.category == "safety"]
    # finishing after a second dose must not say "Medicine taken. Well done."
    end = feed(machine, action(60, "drinking", holding=2) + [scene(65)])
    assert "Please check your medicine" in end[-1].text and "Medicine taken" not in end[-1].text


def test_second_dose_after_the_routine_finished(machine):
    feed(
        machine,
        action(0, "pouring", holding=1)
        + [scene(5)]
        + action(10, "taking_pill")
        + [scene(15)]
        + action(20, "drinking", holding=2)
        + [scene(25)],
    )
    assert machine.status.finished
    msgs = feed(machine, action(60, "taking_pill"))
    assert [m.category for m in msgs] == ["safety"]


def test_flicker_right_after_the_pill_is_not_a_second_dose(machine):
    # completion happens when the first segment ends (frame 14); a segment starting there is the same action
    msgs = feed(machine, action(10, "taking_pill") + action(14, "taking_pill"))
    assert not [m for m in msgs if m.category == "safety"]


# ---------------------------------------------------------------------- whole pipeline
def run_pipeline(cfg, variant):
    sc = generate_medicine_scenario(variant, fps=FPS)
    c = cfg.updated(
        {
            "assist": {"active_task": MEDICINE_TASK, "modalities": {"audio": False}},
            "output": {"save_audio": False},
            "vlm": {"async_mode": False},
        }
    )
    pipe = Pipeline(c, build_stages(c, scenario=sc, activity_mode="rules", use_vlm=False))
    pipe.start(None, None)
    for f in sc.frames:
        pipe.process_frame(None, f.frame_idx, f.timestamp, (sc.width, sc.height))
    out = pipe.finish()
    pipe.close()
    return out


@pytest.mark.parametrize(
    "variant, done, issue",
    [
        ("normal", ["pour_water", "take_pill", "drink"], None),
        ("forgot_pill", ["pour_water", "drink"], "missed"),
        ("double_dose", ["pour_water", "take_pill", "drink"], "repeated"),
    ],
)
def test_pipeline_on_simulated_medicine_sessions(cfg, variant, done, issue):
    out = run_pipeline(cfg, variant)
    task = out["task"]
    assert [c["step"] for c in task["completions"]] == done
    assert [i["type"] for i in task["issues"]] == ([issue] if issue else [])
    texts = [f["text"] for f in out["feedback"]]
    assert len(texts) == len(set(texts))  # no repeated messages
    if issue == "repeated":
        assert any(f["category"] == "safety" and "second dose" in f["text"] for f in out["feedback"])

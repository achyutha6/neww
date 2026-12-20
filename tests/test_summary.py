"""Video analysis summary (requirement 10): only recorded facts, in order, unclear stated."""

import pytest

from hbu.assist.strings import Strings
from hbu.assist.summary import ObjectTally, fmt_duration, summarize
from hbu.config import load_yaml
from hbu.schemas import BBox, FrameContext, Track


@pytest.fixture
def specs(cfg):
    return load_yaml(cfg.path(cfg.activity.activities_file))["activities"]


@pytest.fixture
def strings(cfg):
    return Strings(cfg.path(cfg.assist.strings_dir))


def ev(label, start_s, end_s, objects=(), evidence=()):
    return {
        "activity_label": label,
        "start_frame": round(start_s * 10),
        "end_frame": round(end_s * 10) - 1,
        "objects": list(objects),
        "evidence": list(evidence),
    }


def test_summary_follows_the_timeline(specs, strings):
    events = [
        ev("idle", 0, 2),
        ev("picking_up_object", 2, 3, ["cup"]),
        ev("drinking", 3, 6, ["cup"]),
        ev("unclear", 6, 9, evidence=["hands not visible"]),
        ev("drinking", 9, 12, ["cup"]),
        ev("placing_object", 12, 13, ["cup"]),
    ]
    s = summarize(events, 10, 130, specs, strings, objects=["cup", "dining table"])
    assert s["text"] == (
        "The video lasts 13 s. The person was seen picking up the cup, then drinking from the cup (2 times), "
        "then putting the cup down. Objects in view: cup and dining table. "
        "Resting, with nothing in the hands, for 2 s in total. "
        "The activity was unclear for 3 s in total because the hands were not visible."
    )
    order = [x["activity"] for x in s["sequence"]]
    assert order == ["picking up the cup", "drinking from the cup", "putting the cup down"]
    assert s["unclear_s"] == 3.0 and s["idle_s"] == 2.0


def test_summary_never_names_an_object_that_was_not_seen(specs, strings):
    # the kettle was only a guess (not in the steady objects): neutral wording
    s = summarize([ev("pouring", 0, 4, ["kettle"])], 10, 40, specs, strings, objects=["bottle"])
    assert "The person was seen pouring." in s["text"] and "kettle" not in s["text"]


def test_summary_with_nothing_recognised_routine_and_synthetic(specs, strings):
    task = {
        "title": "Make tea",
        "steps": [
            {"title": "Pour water", "status": "done"},
            {"title": "Stir the tea", "status": "missed"},
            {"title": "Drink", "status": "done_late"},
        ],
    }
    s = summarize([ev("unclear", 0, 5)], 10, 50, specs, strings, task=task, synthetic=True)
    assert s["text"] == (
        "The video lasts 5 s. The perception was simulated (SYNTHETIC). No activity was recognised. "
        "No object was seen steadily. The activity was unclear for 5 s in total. "
        'Routine "Make tea": 2 of 3 steps done. Missed: Stir the tea.'
    )


def test_object_tally_uses_the_name_the_detection_supports():
    tally = ObjectTally()
    kettle = Track(1, "kettle", BBox(0, 0, 10, 10), raw_label="bottle")
    cup = Track(2, "cup", BBox(20, 0, 30, 10), raw_label="cup")
    person = Track(3, "person", BBox(0, 0, 100, 100))
    ghost = Track(4, "knife", BBox(40, 0, 50, 10), ghost=True)
    for i in range(20):
        tally.add(FrameContext(i, i / 10, (640, 480), objects=[kettle, cup, person, ghost]))
    assert tally.steady(10, 1.0) == ["bottle", "cup"]  # guessed name not used; person and ghosts ignored
    kettle.confirmed_label = "kettle"
    for i in range(20):
        tally.add(FrameContext(i, i / 10, (640, 480), objects=[kettle]))
    assert "kettle" in tally.steady(10, 1.0)
    assert tally.steady(10, 3.0) == []  # nothing seen for 3 s in total


def test_durations():
    assert [fmt_duration(x) for x in (0.4, 59.6, 60, 125)] == ["0 s", "1 min", "1 min", "2 min 5 s"]

"""Objects around the person (requirement 2): nearest first, in the hand / on the ... / near; far
objects left out; used in the live description, the live status and the photo analysis."""

from __future__ import annotations

import numpy as np

from hbu.alerts import MockPlayer, MockSink
from hbu.live.behaviour import SeenObject
from hbu.live.monitor import LiveMonitor
from hbu.perception.around import around_text, box_gap, objects_around
from hbu.perception.relations import Relation
from hbu.pose.estimator import MockPoseEstimator
from hbu.safety.config import load_safety_config
from hbu.schemas import BBox, PersonState

PERSON = BBox(200, 100, 300, 400)  # 300 px tall


def person() -> PersonState:
    k = np.zeros((17, 3))
    k[:, 2] = 0.9
    k[:, 0], k[:, 1] = 250, 250
    k[10, :2] = (320, 260)  # right wrist, holding something to the side
    return PersonState(1, PERSON, pose=k)


def obj(label, box, conf=0.8):
    return SeenObject(label, conf, BBox(*box), 0.0)


def test_gap_between_boxes():
    assert box_gap(BBox(0, 0, 10, 10), BBox(5, 5, 20, 20)) == 0
    assert box_gap(BBox(0, 0, 10, 10), BBox(13, 14, 20, 20)) == 5


def test_objects_around_nearest_first_with_where():
    objs = [obj("phone", (310, 245, 330, 280)), obj("cup", (340, 300, 370, 340)),
            obj("dining table", (300, 330, 600, 470)), obj("tv", (1200, 0, 1400, 100)), obj("person", (0, 0, 50, 50))]
    items = objects_around(person(), objs, [Relation("cup", "on", "dining table", 0.8)])
    assert [i["label"] for i in items] == ["phone", "dining table", "cup"]
    assert items[0]["where"] == "in the hand" and items[2]["where"] == "on the dining table"
    assert "tv" not in {i["label"] for i in items}  # more than 1.5 person heights away
    assert around_text(items) == "Around you: a phone in your hand, a dining table and a cup on the dining table."
    assert around_text([]) == ""


def test_live_status_and_description_list_objects_around(cfg, tmp_path):
    s = load_safety_config(cfg.path(cfg.safety_file)).updated({"alerts": {"dir": str(tmp_path / "a")}})
    clock = {"t": 5.0}
    m = LiveMonitor(cfg, s, estimator=MockPoseEstimator([]), player=MockPlayer(), sinks=[MockSink()],
                    speak=lambda _: None, clock=lambda: clock["t"])  # fmt: skip
    m.persons = [person()]
    m.person_actions = {1: "standing"}
    for t in (5.0, 8.0):  # "visible" after 2 scans
        m._scan_result(t, [obj("cell phone", (310, 245, 330, 280)), obj("chair", (330, 250, 420, 400))])
    st = m.status()
    assert [i["label"] for i in st["around"]] == ["cell phone", "chair"]
    assert st["description"] == "You are standing. Around you: a cell phone in your hand and a chair."
    m.close()


def test_furniture_is_never_in_the_hand():
    part_of_chair = obj("chair", (310, 245, 360, 300))  # small in view, right at the wrist
    assert objects_around(person(), [part_of_chair])[0]["where"] == "near"

"""Step 13 (addition B): object-to-object relations on / next to / near from boxes, with a confidence
threshold, smoothing against flicker, live status and the video summary."""

from __future__ import annotations

from dataclasses import dataclass

from hbu.alerts import MockPlayer, MockSink
from hbu.assist.strings import Strings
from hbu.assist.summary import ObjectTally, summarize
from hbu.live.behaviour import SeenObject
from hbu.live.monitor import LiveMonitor
from hbu.perception.relations import RelationTracker, near_conf, next_to_conf, on_conf, relations
from hbu.pose.estimator import MockPoseEstimator
from hbu.safety.config import load_safety_config
from hbu.schemas import BBox, FrameContext, Track


@dataclass
class Obj:
    label: str
    bbox: BBox
    conf: float = 0.8


TABLE = BBox(100, 300, 540, 470)
KEYS = BBox(200, 270, 240, 310)  # bottom edge just inside the top of the table
WALLET = BBox(250, 265, 310, 312)
CUP_FAR = BBox(480, 120, 520, 170)  # in the air, far from the table top


def text(rels):
    return {r.text for r in rels}


def test_geometry_of_on_next_to_and_near():
    assert on_conf(KEYS, TABLE, 0.35) > 0.5
    assert on_conf(CUP_FAR, TABLE, 0.35) == 0  # above the table, not on it (no guess)
    assert next_to_conf(KEYS, WALLET, 0.6) > 0.5
    assert next_to_conf(KEYS, BBox(200, 40, 240, 80), 0.6) == 0  # different height
    assert near_conf(KEYS, BBox(290, 235, 330, 275), 2.5) > 0  # about 2.4 object sizes apart
    assert near_conf(KEYS, CUP_FAR, 2.5) == 0


def test_relations_of_a_scene(cfg):
    objs = [Obj("dining table", TABLE), Obj("keys", KEYS), Obj("wallet", WALLET), Obj("person", BBox(0, 0, 90, 400))]
    got = text(relations(objs, cfg.relations))
    assert {"keys on dining table", "wallet on dining table", "keys next to wallet", "wallet next to keys"} <= got
    assert not any("person" in t for t in got)
    weak = [Obj("dining table", TABLE), Obj("keys", KEYS, conf=0.1)]
    assert relations(weak, cfg.relations) == []  # below min_object_conf: not used


def test_tracker_needs_repeats_and_ignores_a_one_frame_flicker(cfg):
    tr = RelationTracker(cfg.relations)
    scene = relations([Obj("table", TABLE), Obj("keys", KEYS)], cfg.relations)
    assert tr.update(scene, 0.0) == []  # seen once: not yet reported
    assert text(tr.update(scene, 1.0)) == {"keys on table"}
    assert text(tr.update([], 2.0)) == set()  # one missing frame halves the confidence: below 0.55
    for t in (3.0, 4.0):
        held = tr.update(scene, t)
    assert text(held) == {"keys on table"} and tr.last_seen(("keys", "on", "table")) == 4.0


def test_live_status_lists_relations(cfg, tmp_path):
    s = load_safety_config(cfg.path(cfg.safety_file)).updated({"alerts": {"dir": str(tmp_path / "a")}})
    clock = {"t": 10.0}
    m = LiveMonitor(cfg, s, estimator=MockPoseEstimator([]), player=MockPlayer(), sinks=[MockSink()],
                    speak=lambda _: None, clock=lambda: clock["t"])  # fmt: skip
    scan = [SeenObject("dining table", 0.8, TABLE, 0.0), SeenObject("cell phone", 0.7, KEYS, 0.0)]
    for _ in range(3):
        clock["t"] += 1
        m._scan_result(clock["t"], scan)
    assert "cell phone on dining table" in {r["text"] for r in m.status()["relations"]}
    m.close()


def test_video_summary_names_steady_relations(cfg):
    tally = ObjectTally(relations=cfg.relations)
    for i in range(30):
        ctx = FrameContext(i, i / 15, (640, 480))
        ctx.objects = [Track(1, "table", TABLE, conf=0.9), Track(2, "cup", KEYS, conf=0.9)]
        tally.add(ctx)
    rels = tally.steady_relations(15, 1.0)
    assert rels == ["cup on table"]
    out = summarize([], 15, 30, {}, Strings(cfg.path(cfg.assist.strings_dir), "en"), objects=["cup"], relations=rels)
    assert "Where things were: cup on table." in out["text"] and out["relations"] == rels

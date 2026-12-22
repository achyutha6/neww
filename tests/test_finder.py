"""Step 14 (addition B): object finding and spoken locations, the PROPOSED searching definition, the
"Where are my ...?" route, and the Q8 output setting. Locations only from recent relations above the
threshold; otherwise "I can't find ..."; never spoken during a fall check."""

from __future__ import annotations

import numpy as np

from hbu.alerts import MockPlayer, MockSink
from hbu.live.behaviour import SeenObject
from hbu.live.finder import ObjectFinder, SearchDetector
from hbu.live.monitor import LiveMonitor
from hbu.perception.relations import Relation
from hbu.pose.estimator import MockPoseEstimator
from hbu.safety.config import FinderCfg, load_safety_config
from hbu.schemas import BBox, PersonState

TABLE, KEYS, WALLET = BBox(100, 300, 540, 470), BBox(200, 270, 240, 310), BBox(250, 265, 310, 312)


def test_where_speaks_only_recent_supported_locations():
    f = ObjectFinder(FinderCfg())
    assert f.where("keys", 0.0) == ("I can't find your keys.", False)
    f.update([Relation("keys", "on", "table", 0.8), Relation("keys", "next to", "wallet", 0.7),
              Relation("cell phone", "near", "cup", 0.9)], t=10.0)  # fmt: skip
    assert f.where("keys", 20.0) == ("Your keys are on the table, next to the wallet.", True)
    assert f.where("phone", 20.0)[1] is False  # "near" alone is not a location worth saying
    f.update([Relation("cell phone", "on", "desk", 0.9)], t=30.0)
    assert f.where("phone", 40.0) == ("Your phone is on the desk.", True)  # detector label "cell phone"
    assert f.where("keys", 10.0 + 301)[1] is False  # older than recent_s: "I can't find"


def pose(yaw_px: float) -> np.ndarray:
    k = np.zeros((17, 3))
    k[:, 2] = 0.9
    k[5, :2], k[6, :2], k[0, :2] = (280, 200), (360, 200), (320 + yaw_px, 160)
    return k


def test_searching_needs_reaching_walking_and_looking_around():
    d = SearchDetector(FinderCfg())
    t, started = 0.0, []
    plan = ["walking"] * 8 + ["reaching"] * 3 + ["standing"] * 2 + ["bending"] * 3 + ["walking"] * 6
    for i, a in enumerate(plan):
        started.append(d.update(t, pose(30 if i % 4 < 2 else -30), a))
        t += 0.5
    assert any(started) and d.searching
    calm = SearchDetector(FinderCfg())
    for i in range(40):  # walking and looking around, but nothing reached for
        calm.update(i * 0.5, pose(30 if i % 4 < 2 else -30), "walking")
    assert not calm.searching and calm.evidence()["reaches"] == 0


def monitor(cfg, tmp_path, clock, output="both"):
    s = load_safety_config(cfg.path(cfg.safety_file)).updated({"alerts": {"dir": str(tmp_path / "a")}})
    c = cfg.updated({"assist": {"output": output}})
    m = LiveMonitor(c, s, estimator=MockPoseEstimator([]), player=MockPlayer(), sinks=[MockSink()],
                    speak=lambda _: None, clock=lambda: clock["t"])  # fmt: skip
    m.spoken = []
    m._speak_task = m.spoken.append
    return m


def test_where_button_after_a_live_scan_and_output_setting(cfg, tmp_path):
    clock = {"t": 0.0}
    m = monitor(cfg, tmp_path, clock)
    assert m.where("keys")["found"] is False and m.spoken == ["I can't find your keys."]
    scan = [SeenObject("dining table", 0.8, TABLE, 0.0), SeenObject("cell phone", 0.7, KEYS, 0.0)]
    for _ in range(3):
        clock["t"] += 1
        m._scan_result(clock["t"], scan)
    r = m.where("phone")
    assert r == {"object": "phone", "text": "Your phone is on the dining table.", "found": True}
    assert m.status()["finder"]["messages"][-1]["text"] == r["text"]
    m.test_alarm(t=clock["t"])  # fall priority: shown, never spoken during a fall check or alarm
    m.where("phone")
    assert m.spoken[-1] == r["text"] and len(m.spoken) == 2
    m.close()
    quiet = monitor(cfg, tmp_path, clock, output="text")
    quiet.where("wallet")
    assert quiet.spoken == [] and quiet.status()["finder"]["messages"][-1]["text"] == "I can't find your wallet."
    quiet.close()


def test_searching_announces_known_locations(cfg, tmp_path):
    clock = {"t": 0.0}
    m = monitor(cfg, tmp_path, clock)
    for _ in range(3):
        clock["t"] += 1
        m._scan_result(clock["t"], [SeenObject("dining table", 0.8, TABLE, 0.0),
                                    SeenObject("cell phone", 0.7, KEYS, 0.0)])  # fmt: skip
    m.search.update = lambda t, p, a: True  # searching recognised now
    m._searching(5.0, [PersonState(1, BBox(0, 0, 100, 300), pose=pose(0))])
    assert m.spoken == ["Are you looking for something? Your phone is on the dining table."]
    m._searching(6.0, [PersonState(1, BBox(0, 0, 100, 300), pose=pose(0))])
    assert len(m.spoken) == 1  # cooldown
    m.close()


def test_where_route(cfg, tmp_path):
    from fastapi.testclient import TestClient

    from hbu.app.api import create_app

    m = monitor(cfg, tmp_path, {"t": 0.0})
    client = TestClient(create_app(cfg, live=m))
    r = client.post("/live/where/keys")
    assert r.status_code == 200 and r.json() == {"object": "keys", "text": "I can't find your keys.", "found": False}
    assert client.post("/live/where/umbrella").status_code == 404
    m.close()

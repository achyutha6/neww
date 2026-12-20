"""Records (requirement 11, Q9): analyses and live events as text, 30-day clean-up, CSV export."""

from __future__ import annotations

import csv
import io
import json
import shutil
import time
from datetime import date, datetime

import pytest
from fastapi.testclient import TestClient

from hbu.records import Records, analysis_record

RESULT = {
    "meta": {"frames": 150, "fps_processed": 15.0, "synthetic_perception": True, "source": "C:/Users/x/v.mp4"},
    "video_summary": {"text": "The video lasts 10 s. The person was seen drinking from the cup.", "objects": ["cup"]},
    "activity_events": [
        {"activity_label": "idle", "start_frame": 0, "end_frame": 29, "confidence": 0.7},
        {"activity_label": "drinking", "start_frame": 30, "end_frame": 149, "confidence": 0.9,
         "objects": ["cup"], "evidence": ["cup at the mouth"]},
    ],  # fmt: skip
    "descriptions": [{"timestamp": 2.0, "text": "You are drinking from the cup."}],
    "feedback": [{"timestamp": 2.1, "category": "descriptive", "text": "=You are drinking from the cup."}],
    "frames": [{"frame_idx": 0}],
    "task": None,
}


@pytest.fixture
def rec(tmp_path):
    return Records(tmp_path / "records" / "analyses", tmp_path / "records", keep_days=30)


def test_analysis_record_keeps_labels_and_text_only(rec):
    rid = rec.save_analysis(RESULT, "v.mp4", "upload", now=datetime(2026, 12, 20, 9, 30, 0))
    r = rec.get_analysis(rid)
    assert r["headline"] == "v.mp4: 10 s, 1 activity" and r["synthetic"] is True
    assert r["summary"].startswith("The video lasts 10 s.") and r["objects"] == ["cup"]
    assert r["activities"][1] == {"label": "drinking", "start_s": 2.0, "end_s": 10.0, "confidence": 0.9,
                                  "objects": ["cup"], "evidence": ["cup at the mouth"]}  # fmt: skip
    assert r["prompts"][0]["text"].endswith("cup.") and r["observations"][0]["time_s"] == 2.0
    text = json.dumps(r)
    assert "frames" not in r and "C:/Users" not in text  # no per-frame log, no full path, no video
    assert rec.list_analyses()[0]["id"] == rid
    assert rec.get_analysis("../../etc/passwd") is None and rec.get_analysis("analysis_x") is None


def test_cleanup_deletes_only_old_records_of_the_app(rec, tmp_path):
    a, live = rec.analyses_dir, rec.live_dir
    a.mkdir(parents=True)
    old = [a / "analysis_20261101-080000_abcdef12.json", live / "events_2026-11-01.jsonl",
           live / "activity_2026-11-01.json"]  # fmt: skip
    new = [a / "analysis_20261215-080000_abcdef12.json", live / "events_2026-12-15.jsonl",
           live / "activity_2026-12-15.json"]  # fmt: skip
    other = [a / "notes_20261101.json", live / "activity_2026-11-01.json.bak", live / "events_2026-11-01.txt",
             live / "my_photo.jpg", live / "sub" / "events_2026-11-01.jsonl", tmp_path / "events_2026-11-01.jsonl",
             live / "events_2026-02-30.jsonl"]  # fmt: skip
    for p in old + new + other:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}", encoding="utf-8")
    deleted = rec.cleanup(today=date(2026, 12, 20))
    assert sorted(deleted) == sorted(p.name for p in old)
    assert not any(p.exists() for p in old)
    assert all(p.exists() for p in new + other)  # newer records and every other file stay
    rec.keep_days = 0
    assert rec.cleanup(today=date(2030, 1, 1)) == []  # 0 = keep everything


def test_live_event_log_per_day_and_never_raises(rec, tmp_path):
    rec.append_event({"kind": "prompt", "text": "Time for a short break.", "obj": {"x": 1}}, datetime(2026, 12, 20, 9))
    rec.append_event({"kind": "fall", "text": "person 1: CHECK_IN"}, datetime(2026, 12, 20, 10))
    assert rec.event_days() == ["2026-12-20"]
    rows = rec.events("2026-12-20")
    assert [r["kind"] for r in rows] == ["prompt", "fall"] and "obj" not in rows[0]
    rec.events_path("2026-12-20").write_text(rec.events_path("2026-12-20").read_text() + '{"half', encoding="utf-8")
    assert len(rec.events("2026-12-20")) == 2  # a half-written line after a power cut is skipped
    broken = Records(tmp_path / "a", tmp_path / "file.txt")
    (tmp_path / "file.txt").write_text("not a folder")
    broken.append_event({"kind": "x", "text": "y"})  # logged, not raised


def test_csv_export_has_activities_observations_and_prompts(rec):
    rec.save_analysis(RESULT, "v.mp4", "upload", now=datetime(2026, 12, 20, 9, 30, 0))
    rec.append_event({"kind": "prompt", "text": "Time for a short break."}, datetime(2026, 12, 20, 11))
    rec.live_dir.mkdir(parents=True, exist_ok=True)
    (rec.live_dir / "activity_2026-12-20.json").write_text(
        json.dumps({"date": "2026-12-20", "seconds": {"sitting": 600}, "events": [{"kind": "prompt", "text": "dup"}]})
    )
    (rec.live_dir / "activity_2026-12-19.json").write_text(
        json.dumps({"date": "2026-12-19", "seconds": {}, "events": [{"time": "08:00", "kind": "note", "text": "old"}]})
    )
    rows = list(csv.DictReader(io.StringIO(rec.export_csv())))
    kinds = {(r["source"], r["type"]) for r in rows}
    assert {("video analysis", "activity"), ("video analysis", "observation"), ("video analysis", "prompt"),
            ("live", "activity"), ("live", "prompt"), ("live", "observation")} <= kinds  # fmt: skip
    assert next(r for r in rows if r["label"] == "sitting")["value"] == "10.0"  # minutes
    texts = [r["text"] for r in rows]
    assert "old" in texts and "dup" not in texts  # day files' own list only where no event log exists
    assert "'=You are drinking from the cup." in texts  # formula-safe for spreadsheets


def test_analysis_record_with_routine():
    data = {**RESULT, "task": {"title": "Make tea", "steps": [{"title": "Pour water", "status": "done", "x": 1}]}}
    r = analysis_record(data, "analysis_20261220-093000_abcdef12", "sample tea_normal", "sample", datetime.now())
    assert r["routine"] == "Make tea" and r["task"]["steps"] == [{"title": "Pour water", "status": "done"}]


# ---------------------------------------------------------------------- API (temp configs and outputs)
@pytest.fixture
def client(cfg, tmp_path):
    shutil.copytree(cfg.path("configs"), tmp_path / "configs", ignore=shutil.ignore_patterns("*.local.*"))
    (tmp_path / "data" / "samples").mkdir(parents=True)
    for f in ("tea_normal.mp4", "tea_normal.gt.json"):  # the bundled sample (rendered if missing)
        if cfg.path(f"data/samples/{f}").is_file():
            shutil.copy(cfg.path(f"data/samples/{f}"), tmp_path / "data" / "samples" / f)
    c = cfg.model_copy(update={"root": tmp_path})
    from hbu.alerts import MockPlayer, MockSink
    from hbu.app.api import create_app
    from hbu.live.monitor import LiveMonitor
    from hbu.pose.estimator import MockPoseEstimator
    from hbu.safety.config import safety_config

    m = LiveMonitor(c, safety_config(c), estimator=MockPoseEstimator([]), player=MockPlayer(), sinks=[MockSink()],
                    speak=lambda _: None)  # fmt: skip
    with TestClient(create_app(c, live=m, env_file=tmp_path / "none.env")) as tc:
        yield tc, c
    m.close()


def test_sample_analysis_is_kept_listed_and_exported(client):
    tc, c = client
    job = tc.post("/analyze/sample", params={"scenario": "tea", "variant": "normal"}).json()["job_id"]
    deadline = time.monotonic() + 120
    while tc.get(f"/jobs/{job}").json()["status"] not in ("done", "failed") and time.monotonic() < deadline:
        time.sleep(0.2)
    result = tc.get(f"/jobs/{job}/result").json()
    rid = result["record_id"]
    files = list((c.path(c.output.dir) / "records" / "analyses").iterdir())
    assert [f.name for f in files] == [f"{rid}.json"]  # one JSON, nothing else (no video, no images)
    listed = tc.get("/records").json()
    assert listed["keep_days"] == 30 and listed["analyses"][0]["headline"].startswith("sample tea_normal:")
    rec = tc.get(f"/records/analyses/{rid}").json()
    assert rec["synthetic"] is True and rec["summary"] == result["video_summary"]["text"]
    assert tc.get("/records/analyses/nope").status_code == 404
    assert tc.get("/records/events/../../x").status_code in (400, 404)
    r = tc.get("/records/export.csv")
    assert r.headers["content-type"].startswith("text/csv") and "attachment" in r.headers["content-disposition"]
    assert "video analysis,analysis_" in r.text and "activity" in r.text


def test_keep_days_is_a_setting(client):
    tc, c = client
    assert tc.get("/settings").json()["keep_days"] == 30
    assert tc.post("/settings", json={"keep_days": 7}).json()["keep_days"] == 7
    assert "keep_days: 7" in (c.path("configs") / "safety.local.yaml").read_text(encoding="utf-8")
    assert tc.get("/records").json()["keep_days"] == 7
    assert tc.post("/settings", json={"keep_days": -1}).status_code == 422


def test_live_events_go_to_disk_only_for_a_live_camera(cfg, tmp_path):
    from hbu.alerts import MockPlayer, MockSink
    from hbu.live.camera import FakeCamera
    from hbu.live.monitor import LiveMonitor
    from hbu.pose.estimator import MockPoseEstimator
    from hbu.safety.config import safety_config

    scfg = safety_config(cfg).updated({"alerts": {"dir": str(tmp_path / "alerts")}, "actions": {"mode": "rules"}})
    m = LiveMonitor(cfg, scfg, estimator=MockPoseEstimator([]), player=MockPlayer(), sinks=[MockSink()],
                    speak=lambda _: None)  # fmt: skip
    try:
        m.start(FakeCamera([], live=False, fps=30.0), time_scale=3.0)  # a video file: nothing on disk
        m.stop()
        assert m.records().event_days() == []
        m.start(FakeCamera([], live=True))
        m.stop()
        rows = m.records().events(m.records().event_days()[0])
        assert any(r["kind"] == "start" for r in rows) and all(set(r) >= {"time", "kind", "text"} for r in rows)
    finally:
        m.close()

"""Body actions (rules, classifier, events with domain="body"), the SYNTHETIC fall sample
files with ground truth, the fall evaluation, and the body action in the live status."""

from __future__ import annotations

import json

import pytest

from hbu.pose.actions import (
    BODY_ACTIONS,
    BodyActionClassifier,
    BodyActionRecognizer,
    frame_dataset,
    recognize_sequence,
    rule_action,
)
from hbu.safety.config import load_safety_config
from hbu.safety.fall_eval import SAMPLES, evaluate_samples, expected_alarm_t, load_sample_frames, make_sample
from hbu.schemas import ActivityEvent, PersonState
from hbu.synthetic.skeleton import SCENARIOS, scenario


@pytest.fixture
def scfg(cfg, tmp_path):
    return load_safety_config(cfg.path(cfg.safety_file)).updated({"alerts": {"dir": str(tmp_path / "alerts")}})


@pytest.fixture(scope="module")
def small_clf():
    X, y = [], []
    for name in SCENARIOS:
        xs, ys = frame_dataset(scenario(name, 5, seed=0))
        X += xs
        y += ys
    return BodyActionClassifier.train(X, y)


def majority(rec_out_labels):
    return max(set(rec_out_labels), key=rec_out_labels.count)


def labels_during(name, label, mode="rules", clf=None, fps=10):
    rec = BodyActionRecognizer(clf, mode=mode)
    got = []
    for f in scenario(name, fps, seed=7):
        out = rec.update([] if f.keypoints is None else [PersonState(1, f.bbox, pose=f.keypoints)], f.t)
        if f.label == label and 1 in out:
            got.append(out[1])
    return got


@pytest.mark.parametrize(
    "name,label,action",
    [
        ("walk", "stand", "standing"),
        ("sit_chair", "sit", "sitting"),
        ("walk", "walking", "walking"),
        ("lie_down", "lie", "lying_down"),
        ("wave", "wave", "waving"),
        ("bend_pick_up", "bend", "bending"),
    ],
)
def test_rules_recognise_each_action(name, label, action):
    assert majority(labels_during(name, label)) == action


def test_falling_is_reported_during_the_fall():
    assert "falling" in labels_during("fall_moving", "falling") + labels_during("fall_moving", "lie")[:5]


def test_rule_thresholds_are_explicit():
    base = {k: 0.0 for k in ("centre_drop", "window_drop", "drop_speed", "motion", "horizontal_speed", "wrist_swing")}
    base.update(torso_deg=5.0, thigh_vertical=1.0, wrist_raise=-0.5, aspect=0.3)
    assert rule_action(base)[0] == "standing"
    assert rule_action({**base, "horizontal_speed": 0.3})[0] == "walking"
    assert rule_action({**base, "thigh_vertical": 0.1})[0] == "sitting"
    assert rule_action({**base, "torso_deg": 90, "centre_drop": 0.5})[0] == "lying_down"
    assert (
        rule_action({**base, "torso_deg": 90, "centre_drop": 0.5, "window_drop": 0.4, "drop_speed": 1.0})[0]
        == "falling"
    )


def test_classifier_and_hybrid_on_held_out_seed(small_clf):
    r = recognize_sequence(scenario("wave", 10, seed=123), small_clf)
    keep = [i for i, g in enumerate(r["truth"]) if g is not None]
    for mode in ("classifier", "hybrid"):
        acc = sum(r["pred"][mode][i] == r["truth"][i] for i in keep) / len(keep)
        assert acc > 0.8, mode
    assert set(small_clf.meta["classes"]) <= set(BODY_ACTIONS)


def test_recognizer_emits_body_domain_events(small_clf):
    rec = BodyActionRecognizer(small_clf)
    for i, f in enumerate(scenario("sit_chair", 10, seed=1)):
        rec.update([] if f.keypoints is None else [PersonState(4, f.bbox, pose=f.keypoints)], f.t, i)
    assert rec.events and all(isinstance(e, ActivityEvent) and e.domain == "body" for e in rec.events)
    assert {"standing", "sitting"} <= {e.activity_label for e in rec.events}
    assert rec.events[0].to_dict()["domain"] == "body" and rec.events[0].participants == ["person_4"]
    assert ActivityEvent("pour", 0.9, 0, 5).to_dict()["domain"] == "hand_object"  # interaction layer default


def test_classifier_save_load(small_clf, tmp_path):
    small_clf.save(tmp_path / "m.joblib")
    loaded = BodyActionClassifier.load(tmp_path / "m.joblib")
    assert loaded is not None and loaded.meta["data"] == "SYNTHETIC skeletons"
    assert BodyActionClassifier.load(tmp_path / "missing.joblib") is None


# ---------------------------------------------------------------------- samples and evaluation
def test_sample_files_have_ground_truth(scfg, tmp_path):
    s = make_sample("fall_clutch_chest", scfg)
    path = tmp_path / "s.json"
    path.write_text(json.dumps(s), encoding="utf-8")
    data, frames = load_sample_frames(path)
    gt = data["ground_truth"]
    assert data["SYNTHETIC"] and gt["expect_alarm"] and gt["timer"] == "urgent"
    assert gt["expected_alarm_t"] == pytest.approx(3.0 + 60 * 0.5)
    assert len(frames) == len(scenario("fall_clutch_chest", 10)) and frames[0].keypoints.shape == (17, 3)


def test_required_samples_exist():
    falls = {"fall_no_recovery", "fall_recover_10s", "fall_recover_40s", "fall_wave_cancel", "fall_no_movement",
             "fall_clutch_chest", "fall_out_of_frame"}  # fmt: skip
    negatives = {"neg_sit_quick", "neg_bend_pick_up", "neg_slow_lie_down", "neg_quick_stumble", "neg_leave_upright"}
    assert set(SAMPLES) == falls | negatives
    assert all(SAMPLES[n].kind == "negative" and not SAMPLES[n].expect_alarm for n in negatives)


def test_expected_alarm_follows_the_config(scfg):
    fast = scfg.updated({"fall": {"timeline": {"alarm_s": 40}}})
    assert expected_alarm_t(SAMPLES["fall_no_recovery"], fast) == pytest.approx(43.0)
    assert expected_alarm_t(SAMPLES["neg_sit_quick"], fast) is None


def test_evaluation_all_outcomes_correct(cfg, scfg):
    r = evaluate_samples(cfg, scfg, seeds=[100], fps_list=[3])
    assert r["precision"] == 1.0 and r["recall"] == 1.0
    assert r["hard_negative_false_alarms"] == 0 and r["duplicate_escalations"] == 0
    assert all(d["correct"] == d["runs"] for d in r["per_sample"].values()), r["per_sample"]
    assert 0 <= r["delay_mean_s"] < 1.0


def test_live_status_shows_body_action(cfg, scfg):
    from hbu.alerts import MockPlayer, MockSink
    from hbu.live.monitor import LiveMonitor
    from hbu.pose.estimator import MockPoseEstimator

    m = LiveMonitor(cfg, scfg.updated({"actions": {"mode": "rules"}}), estimator=MockPoseEstimator([]),
                    player=MockPlayer(), sinks=[MockSink()], speak=lambda _: None)  # fmt: skip
    for f in scenario("sit_chair", 10)[:60]:
        m.process(None, f.t, [PersonState(1, f.bbox, pose=f.keypoints)])
    person = m.status()["persons"][0]
    assert person["action"] == "sitting" and person["state"] == "MONITORING"

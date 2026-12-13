import numpy as np
import pytest

from hbu.activity.classifier import ActivityClassifier
from hbu.activity.dataset import synthetic_dataset
from hbu.activity.features import FeatureExtractor
from hbu.activity.rules import RuleEngine, RuleResult, cue_satisfaction
from hbu.activity.stage import HybridActivityStage
from hbu.activity.temporal import TemporalFusion, frame_labels
from hbu.config import ClassifierCfg, load_yaml
from hbu.perception.vocabulary import ObjectVocabulary


@pytest.fixture
def vocab(cfg):
    return ObjectVocabulary.from_file(cfg.path(cfg.vocabulary_file))


@pytest.fixture
def engine(cfg):
    spec = load_yaml(cfg.path(cfg.activity.activities_file))
    return RuleEngine(spec["activities"], 20 / 15)


def test_activity_vocabulary_matches_tea_medicine_and_brush_scenarios(engine):
    assert set(engine.labels) == {
        "pouring",
        "adding_ingredient",
        "stirring",
        "drinking",
        "picking_up_object",
        "placing_object",
        "idle",
        "taking_pill",
        "brushing_teeth",
    }
    from hbu.synthetic import SCENARIOS, generate_scenario

    simulated = {
        f.activity
        for s, (_, variants, _) in SCENARIOS.items()
        for v in variants
        for f in generate_scenario(s, v).frames
    }
    assert simulated <= set(engine.labels)  # every simulated activity has a rule


def test_cue_satisfaction():
    assert cue_satisfaction(0.7, ">=", 0.6) == 1.0
    assert 0 < cue_satisfaction(0.3, ">=", 0.6) < 0.5
    assert cue_satisfaction(0.001, "<=", 0.006) == 1.0
    assert cue_satisfaction(1.0, "<=", 0.006) == 0.0


def test_rules_on_hand_built_windows(cfg, vocab, engine):
    fe = FeatureExtractor(cfg, vocab)
    base = dict.fromkeys(fe.feature_names, 0.0)
    stir = {
        **base,
        "hold:spoon": 1.0,
        "in:spoon|cup": 1.0,
        "near:spoon|cup": 1.0,
        "hand_periodicity": 0.7,
        "hand_circularity": 0.4,
        "hold:any": 1.0,
    }
    pour = {
        **base,
        "hold:kettle": 1.0,
        "above:kettle|cup": 1.0,
        "using:kettle": 1.0,
        "hand_speed_mean": 0.001,
        "hold:any": 1.0,
    }
    idle = {**base, "stillness_ratio": 1.0}
    drink = {**base, "hold:cup": 1.0, "near_face:cup": 1.0, "hold:any": 1.0}
    for feats, label in [(stir, "stirring"), (pour, "pouring"), (idle, "idle"), (drink, "drinking")]:
        top = engine.score(feats)[0]
        assert top.label == label, (label, engine.score(feats)[:3])
        assert top.evidence
    assert "repetitive circular hand motion" in engine.score(stir)[0].evidence


def test_feature_vector_shape_and_determinism(cfg, vocab):
    a = synthetic_dataset(cfg, vocab, [0], variants=("normal",))
    b = synthetic_dataset(cfg, vocab, [0], variants=("normal",))
    X1, y1 = a.arrays()
    X2, _ = b.arrays()
    assert X1.shape[1] == len(FeatureExtractor(cfg, vocab).feature_names)
    np.testing.assert_allclose(X1, X2)
    assert {"pouring", "stirring", "drinking", "adding_ingredient"} <= set(y1)


def test_smoothing_removes_single_window_flicker():
    tf = TemporalFusion(["a", "b", "idle"], 0.5, 0.2, min_windows=2)
    seq = ["a", "a", "b", "a", "a", "b", "b", "b", "a", "b"]
    for i, lbl in enumerate(seq):
        tf.step(i * 5, i * 5 + 4, [(lbl, 0.9)], {}, [], [])
    events = tf.finish(49, "rules")
    labels = [e.activity_label for e in events]
    assert labels == ["a", "b"]
    assert events[1].start_frame == 25
    per_frame = frame_labels(events, 50)
    assert per_frame[24] == "a" and per_frame[25] == "b"


def test_low_scores_fall_back_to_idle():
    tf = TemporalFusion(["a", "idle"], 0.5, 0.4, min_windows=1)
    tf.step(0, 4, [("a", 0.2)], {}, [], [])
    assert tf.current.label == "idle"


def test_fusion_modes():
    rules = [RuleResult("a", 0.9, []), RuleResult("b", 0.1, [])]
    clf = {"a": 0.0, "b": 1.0}
    assert TemporalFusion(["a", "b"], 0.5, 0, 1, mode="rules").fuse(rules, clf)[0][0] == "a"
    assert TemporalFusion(["a", "b"], 0.5, 0, 1, mode="classifier").fuse(rules, clf)[0][0] == "b"
    hybrid = dict(TemporalFusion(["a", "b"], 0.5, 0, 1, mode="hybrid").fuse(rules, clf))
    assert hybrid["a"] == pytest.approx(0.45) and hybrid["b"] == pytest.approx(0.55)


def test_classifier_round_trip(cfg, vocab, tmp_path):
    ds = synthetic_dataset(cfg, vocab, [0, 1], variants=("normal", "skip_step"))
    X, y = ds.arrays()
    clf = ActivityClassifier.new(ds.feature_names, ClassifierCfg(n_estimators=20)).fit(X, list(y))
    path = tmp_path / "clf.joblib"
    clf.save(path)
    loaded = ActivityClassifier.load(path, ds.feature_names)
    assert loaded is not None
    assert loaded.predict(X[:5]) == clf.predict(X[:5])
    assert ActivityClassifier.load(path, ds.feature_names[:-1]) is None
    proba = loaded.predict_proba(X[0])
    assert abs(sum(proba.values()) - 1) < 1e-6


def test_stage_produces_segments_on_tea_session(cfg, vocab):
    from hbu.activity.dataset import synthetic_contexts
    from hbu.synthetic import generate_tea_scenario

    sc = generate_tea_scenario("normal")
    stage = HybridActivityStage(cfg, vocab, mode="rules", load_classifier=False)
    stage.start(None, None)
    for ctx in synthetic_contexts(cfg, vocab, sc, 0):
        stage.process(ctx, None)
    events = stage.finalize()["activity_events"]
    labels = [e["activity_label"] for e in events]
    for needed in ("pouring", "stirring", "drinking"):
        assert needed in labels
    pour = next(e for e in events if e["activity_label"] == "pouring")
    assert pour["evidence"]

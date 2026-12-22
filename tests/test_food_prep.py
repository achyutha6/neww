"""Step 15 (requirement 7): PROPOSED cutting, mixing and cooking rules (rule-only features, classifier
inputs unchanged), labels the classifier does not know scored by the rules alone, a SYNTHETIC cooking
scene, and the activity flow in the summary."""

from __future__ import annotations

from hbu.activity.classifier import ActivityClassifier
from hbu.activity.features import FeatureExtractor
from hbu.activity.temporal import TemporalFusion
from hbu.assist.strings import Strings
from hbu.assist.summary import summarize
from hbu.factory import build_pipeline
from hbu.perception.vocabulary import load_vocabulary
from hbu.synthetic.cooking_scenario import FLOW, generate_cooking_scenario


def test_food_features_stay_outside_the_classifier_inputs(cfg):
    fx = FeatureExtractor(cfg, load_vocabulary(cfg))
    assert not any("food" in n or "cookware" in n or "board" in n for n in fx.feature_names)
    clf = ActivityClassifier.load(cfg.path(cfg.activity.classifier_path), fx.feature_names)
    assert clf is not None  # the trained classifier still matches its inputs (not dropped to rules only)


def test_labels_unknown_to_the_classifier_use_the_rules_alone():
    from hbu.activity.rules import RuleResult

    fusion = TemporalFusion(["stirring", "mixing"], 0.5, 0.3, 1, "unclear", "hybrid")
    ranked = dict(fusion.fuse([RuleResult("mixing", 0.8, []), RuleResult("stirring", 0.4, [])], {"stirring": 0.9}))
    assert ranked["mixing"] == 0.8 and abs(ranked["stirring"] - 0.65) < 1e-9


def _events(cfg, seed):
    sc = generate_cooking_scenario(seed=seed, randomize=seed > 0)
    pipe = build_pipeline(cfg, scenario=sc, annotate=False)
    pipe.start(None, None)
    for f in sc.frames:
        pipe.process_frame(None, f.frame_idx, f.timestamp, (sc.width, sc.height))
    return pipe.finish()["activity_events"]


def test_synthetic_cooking_scene_gives_the_flow(cfg):
    for seed in (0, 1):
        labels = [e["activity_label"] for e in _events(cfg, seed)]
        found = [lab for lab in labels if lab in FLOW]
        assert [lab for i, lab in enumerate(found) if i == 0 or found[i - 1] != lab] == FLOW, labels


def test_summary_flow_leaves_out_handling_and_short_segments(cfg):
    ev = [
        {"activity_label": "picking_up_object", "start_frame": 0, "end_frame": 30},
        {"activity_label": "cutting", "start_frame": 31, "end_frame": 100},
        {"activity_label": "adding_ingredient", "start_frame": 101, "end_frame": 110},  # < 2 s
        {"activity_label": "mixing", "start_frame": 111, "end_frame": 200},
        {"activity_label": "cooking", "start_frame": 201, "end_frame": 300},
    ]
    out = summarize(ev, 15, 301, {}, Strings(cfg.path(cfg.assist.strings_dir), "en"))
    assert out["flow"] == ["cutting", "mixing", "cooking"]
    assert "Activity flow: cutting → mixing → cooking." in out["text"]

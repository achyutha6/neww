"""Step 12 (requirement 5): the body action "reaching" (rules + classifier retrained on SYNTHETIC
skeletons); waving stays waving; a reach never raises a fall alarm (tests/test_fall.py hard negative)."""

from __future__ import annotations

from collections import Counter

from hbu.config import load_config
from hbu.pose.actions import BODY_ACTIONS, FEATURES, BodyActionClassifier, recognize_sequence, rule_action
from hbu.safety.config import safety_config
from hbu.synthetic.skeleton import scenario


def _share(name: str, truth: str, mode: str, clf=None, seed: int = 3) -> float:
    r = recognize_sequence(scenario(name, 10, seed), clf)
    pairs = [(t, p) for t, p in zip(r["truth"], r["pred"][mode], strict=True) if t == truth]
    return Counter(p for _, p in pairs)[truth] / len(pairs)


def test_reaching_is_a_body_action_with_a_feature():
    assert "reaching" in BODY_ACTIONS and "arm_reach" in FEATURES
    still = {k: 0.0 for k in FEATURES} | {"thigh_vertical": 1.0, "wrist_raise": -0.3}
    assert rule_action(still)[0] == "standing"
    assert rule_action(still | {"arm_reach": 0.36})[0] == "reaching"
    assert rule_action(still | {"arm_reach": 0.36, "wrist_raise": 0.2, "wrist_swing": 0.05})[0] == "waving"


def test_rules_find_reaching_and_keep_waving():
    assert _share("reach", "reaching", "rules") >= 0.6
    assert _share("wave", "waving", "rules") >= 0.6
    assert _share("reach", "standing", "rules") >= 0.9  # arms down again: standing


def test_retrained_classifier_knows_reaching():
    cfg = load_config()
    clf = BodyActionClassifier.load(cfg.path(safety_config(cfg).actions.model))
    assert clf is not None and "reaching" in clf.meta["classes"]
    assert _share("reach", "reaching", "hybrid", clf) >= 0.9
    assert _share("wave", "waving", "hybrid", clf) >= 0.8

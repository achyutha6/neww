"""Write the SYNTHETIC fall sample scenarios with ground-truth times to data/samples/falls/.

    python scripts/make_fall_samples.py
    python scripts/live_monitor.py --source data/samples/falls/fall_no_recovery.json --time-scale 10

Each JSON file holds the skeleton keypoints per frame (10 fps), the scripted label and body
action per frame, and the ground truth (fall start, whether an alarm is expected, when it is
due under configs/safety.yaml, and the states that must appear).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hbu.config import load_config  # noqa: E402
from hbu.safety.config import safety_config  # noqa: E402
from hbu.safety.fall_eval import SAMPLES, make_sample  # noqa: E402


def main() -> None:
    cfg = load_config()
    scfg = safety_config(cfg)
    out = cfg.path("data/samples/falls")
    out.mkdir(parents=True, exist_ok=True)
    index = {}
    for name in SAMPLES:
        sample = make_sample(name, scfg)
        (out / f"{name}.json").write_text(json.dumps(sample, separators=(",", ":")), encoding="utf-8")
        index[name] = {"description": sample["description"], **sample["ground_truth"]}
        print(f"{name:20s} alarm expected: {sample['ground_truth']['expected_alarm_t']}")
    (out / "index.json").write_text(json.dumps({"SYNTHETIC": True, "samples": index}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Train the body-action classifier on SYNTHETIC skeletons -> models/body_action_clf.joblib.

    python scripts/train_body_actions.py [--seeds 20]

Training seeds 0..N-1 at 3, 10 and 15 fps (evaluation uses held-out seeds >= 100).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hbu.config import load_config  # noqa: E402
from hbu.safety.config import safety_config  # noqa: E402
from hbu.safety.fall_eval import train_body_classifier  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=20)
    args = ap.parse_args()
    cfg = load_config()
    path = cfg.path(safety_config(cfg).actions.model)
    clf = train_body_classifier(range(args.seeds))
    clf.save(path)
    print(f"Saved {path} ({clf.meta['samples']} SYNTHETIC frames, classes: {', '.join(clf.meta['classes'])})")


if __name__ == "__main__":
    main()

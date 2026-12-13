"""Build the labelled window-feature dataset for the activity classifier.

    python scripts/build_dataset.py                    # synthetic tea + medicine sessions (+ real clips if present)
    python scripts/build_dataset.py --train-seeds 30 --no-real

Writes data/datasets/train.npz (training seeds) and data/datasets/test_synthetic.npz
(held-out seeds), plus data/datasets/real.npz when labelled clips exist in data/labeled/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hbu.activity.dataset import WindowDataset, all_synthetic, real_dataset  # noqa: E402
from hbu.config import load_config  # noqa: E402
from hbu.perception.vocabulary import ObjectVocabulary  # noqa: E402
from hbu.utils.logging import setup_logging  # noqa: E402

TEST_SEED_OFFSET = 1000


def build(train_seeds: int, test_seeds: int, include_real: bool, out_dir: Path) -> dict:
    cfg = load_config()
    vocab = ObjectVocabulary.from_file(cfg.path(cfg.vocabulary_file))
    train = all_synthetic(cfg, list(range(train_seeds)))
    test = all_synthetic(cfg, list(range(TEST_SEED_OFFSET, TEST_SEED_OFFSET + test_seeds)))
    out_dir.mkdir(parents=True, exist_ok=True)
    train.save(out_dir / "train.npz")
    test.save(out_dir / "test_synthetic.npz")
    info = {"train_synthetic": train.summary(), "test_synthetic": test.summary()}
    if include_real:
        real = real_dataset(cfg, vocab, cfg.path("data/labeled"))
        if len(real):
            real.save(out_dir / "real.npz")
        info["real"] = real.summary() if len(real) else {"windows": 0, "note": "no labelled clips in data/labeled/"}
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-seeds", type=int, default=20)
    ap.add_argument("--test-seeds", type=int, default=6)
    ap.add_argument("--no-real", action="store_true")
    ap.add_argument("--out", default="data/datasets")
    args = ap.parse_args()
    setup_logging("INFO")
    info = build(args.train_seeds, args.test_seeds, not args.no_real, Path(args.out))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()


__all__ = ["build", "WindowDataset"]

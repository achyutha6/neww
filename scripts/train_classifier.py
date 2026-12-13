"""Train the RandomForest activity classifier on window features.

    python scripts/build_dataset.py && python scripts/train_classifier.py

Reports grouped 5-fold cross-validation (folds split by sequence so windows of
one session never appear in both train and validation), saves the model to
models/activity_clf.joblib, and writes outputs/classifier/metrics.json and a
confusion-matrix PNG. Metrics are labelled with their data source: they are
SYNTHETIC unless real clips were included.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from hbu.activity.classifier import ActivityClassifier  # noqa: E402
from hbu.activity.dataset import WindowDataset  # noqa: E402
from hbu.config import load_config  # noqa: E402
from hbu.utils.logging import setup_logging, write_json  # noqa: E402
from hbu.viz import confusion_figure  # noqa: E402


def train(data_dir: Path, out_dir: Path, folds: int = 5) -> dict:
    cfg = load_config()
    ds = WindowDataset.load(data_dir / "train.npz")
    real_path = data_dir / "real.npz"
    sources = ["synthetic"]
    if real_path.is_file():
        ds.extend(WindowDataset.load(real_path))
        sources.append("real")
    X, y = ds.arrays()
    groups = np.array(ds.groups)
    labels = sorted(set(y))
    n_folds = min(folds, len(set(groups)))
    preds = np.empty(len(y), dtype=object)
    for tr, va in GroupKFold(n_splits=n_folds).split(X, y, groups):
        clf = ActivityClassifier.new(ds.feature_names, cfg.activity.classifier).fit(X[tr], list(y[tr]))
        preds[va] = clf.predict(X[va])
    data_label = "+".join(sources).upper()
    metrics = {
        "data_source": data_label,
        "note": "Synthetic windows come from the tea-scene simulator (simulated perception)."
        if "real" not in sources
        else "Mix of synthetic and real windows.",
        "cv_folds": n_folds,
        "grouped_by": "sequence",
        "n_windows": int(len(y)),
        "n_sequences": int(len(set(groups))),
        "cv_accuracy": round(float(accuracy_score(y, preds)), 4),
        "cv_macro_f1": round(float(f1_score(y, preds, average="macro")), 4),
        "per_class": classification_report(y, preds, labels=labels, output_dict=True, zero_division=0),
        "labels": labels,
        "confusion_matrix": confusion_matrix(y, preds, labels=labels).tolist(),
    }
    final = ActivityClassifier.new(ds.feature_names, cfg.activity.classifier).fit(X, list(y))
    final.meta = {"data_source": data_label, "n_windows": int(len(y)), "cv_macro_f1": metrics["cv_macro_f1"]}
    model_path = cfg.path(cfg.activity.classifier_path)
    final.save(model_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "metrics.json", metrics)
    confusion_figure(
        np.array(metrics["confusion_matrix"]),
        labels,
        f"Activity classifier, grouped {n_folds}-fold CV ({data_label} data)",
        out_dir / "confusion_matrix.png",
    )
    return {
        "model": str(model_path),
        **{k: metrics[k] for k in ("data_source", "n_windows", "n_sequences", "cv_accuracy", "cv_macro_f1")},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/datasets")
    ap.add_argument("--out", default="outputs/classifier")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    setup_logging("INFO")
    print(json.dumps(train(Path(args.data), Path(args.out), args.folds), indent=2))


if __name__ == "__main__":
    main()

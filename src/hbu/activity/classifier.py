"""Small RandomForest activity classifier over window feature vectors."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from hbu.config import ClassifierCfg

log = logging.getLogger(__name__)


class ActivityClassifier:
    def __init__(
        self, feature_names: list[str], model: RandomForestClassifier | None = None, meta: dict[str, Any] | None = None
    ) -> None:
        self.feature_names = feature_names
        self.model = model
        self.meta = meta or {}

    @classmethod
    def new(cls, feature_names: list[str], cfg: ClassifierCfg) -> ActivityClassifier:
        model = RandomForestClassifier(
            n_estimators=cfg.n_estimators,
            max_depth=cfg.max_depth,
            random_state=cfg.random_state,
            class_weight="balanced",
            n_jobs=-1,
        )
        return cls(feature_names, model)

    @property
    def labels(self) -> list[str]:
        return [str(c) for c in self.model.classes_] if self.model is not None else []

    def fit(self, X: np.ndarray, y: list[str]) -> ActivityClassifier:
        assert self.model is not None
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> list[str]:
        return [str(p) for p in self.model.predict(np.atleast_2d(X))]

    def predict_proba(self, x: np.ndarray) -> dict[str, float]:
        proba = self.model.predict_proba(np.atleast_2d(x))[0]
        return {str(c): float(p) for c, p in zip(self.model.classes_, proba, strict=False)}

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"feature_names": self.feature_names, "model": self.model, "meta": self.meta}, p)

    @classmethod
    def load(cls, path: str | Path, expected_features: list[str] | None = None) -> ActivityClassifier | None:
        p = Path(path)
        if not p.is_file():
            log.info("No activity classifier at %s; using rules only", p)
            return None
        data = joblib.load(p)
        if expected_features is not None and data["feature_names"] != expected_features:
            log.warning(
                "Classifier at %s was trained on different features; retrain with "
                "scripts/train_classifier.py. Using rules only.",
                p,
            )
            return None
        model = data["model"]
        if hasattr(model, "n_jobs"):
            # one feature window per call: a thread pool only adds overhead (and a joblib warning per call)
            model.n_jobs = 1
        return cls(data["feature_names"], model, data.get("meta", {}))

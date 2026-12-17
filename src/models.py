from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    model_type: str  # supervised | unsupervised
    factory: Callable[[], BaseEstimator]


def _supervised_score(model: BaseEstimator, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict(X)


def _isolation_forest_score(model: BaseEstimator, X):
    # decision_function returns larger values for normal points; invert to make larger = riskier.
    return -model.decision_function(X)


def get_model_registry() -> dict[str, ModelSpec]:
    return {
        "logistic_regression": ModelSpec(
            key="logistic_regression",
            display_name="Logistic Regression",
            model_type="supervised",
            factory=lambda: LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        ),
        "random_forest": ModelSpec(
            key="random_forest",
            display_name="Random Forest",
            model_type="supervised",
            factory=lambda: RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
                max_depth=10,
                min_samples_leaf=5,
            ),
        ),
        "support_vector_machine": ModelSpec(
            key="support_vector_machine",
            display_name="Support Vector Machine",
            model_type="supervised",
            factory=lambda: SVC(probability=True, class_weight="balanced", random_state=42, C=0.5, gamma="scale"),
        ),
        "decision_tree": ModelSpec(
            key="decision_tree",
            display_name="Decision Tree",
            model_type="supervised",
            factory=lambda: DecisionTreeClassifier(max_depth=5, min_samples_leaf=10, random_state=42),
        ),
        "k_nearest_neighbors": ModelSpec(
            key="k_nearest_neighbors",
            display_name="K-Nearest Neighbors",
            model_type="supervised",
            factory=lambda: KNeighborsClassifier(n_neighbors=15),
        ),
        "isolation_forest": ModelSpec(
            key="isolation_forest",
            display_name="Isolation Forest",
            model_type="unsupervised",
            factory=lambda: IsolationForest(n_estimators=300, contamination=0.1, random_state=42, max_samples="auto"),
        ),
    }


def get_score_values(model: BaseEstimator, model_type: str, X):
    if model_type == "unsupervised":
        return _isolation_forest_score(model, X)
    return _supervised_score(model, X)


def get_binary_predictions(model: BaseEstimator, model_type: str, X):
    if model_type == "unsupervised":
        raw_pred = model.predict(X)  # 1 normal, -1 anomaly
        return np.where(raw_pred == -1, 1, 0)
    return model.predict(X)

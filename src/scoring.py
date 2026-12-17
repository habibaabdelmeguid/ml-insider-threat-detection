from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.models import get_model_registry
from src.utils import categorize_risk


def compute_dynamic_weights(results_summary: pd.DataFrame) -> pd.DataFrame:
    if results_summary.empty:
        raise ValueError("Cannot compute weights from an empty results summary.")

    weights_df = results_summary[["Model_Key", "Model", "F1_Score"]].copy()
    weights_df["F1_Score"] = pd.to_numeric(weights_df["F1_Score"], errors="coerce").fillna(0.0)

    f1_sum = float(weights_df["F1_Score"].sum())
    if f1_sum <= 0:
        weights_df["Weight"] = 1.0 / len(weights_df)
    else:
        weights_df["Weight"] = weights_df["F1_Score"] / f1_sum

    weights_df = weights_df.sort_values(by="F1_Score", ascending=False).reset_index(drop=True)
    weights_df["Rank"] = range(1, len(weights_df) + 1)
    return weights_df[["Rank", "Model_Key", "Model", "F1_Score", "Weight"]]


def build_dynamic_risk_scores(
    df_dashboard: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    predictions: dict[str, np.ndarray],
    raw_scores: dict[str, np.ndarray],
    weights_df: pd.DataFrame,
) -> dict[str, Any]:
    model_registry = get_model_registry()
    scorer = MinMaxScaler()

    # Align dashboard rows to X_test rows for display.
    if not df_dashboard.empty:
        dashboard_test = df_dashboard.loc[X_test.index].copy()
    else:
        dashboard_test = pd.DataFrame(index=X_test.index)

    risk_results = dashboard_test.reset_index(drop=True)
    risk_results["actual_risk_label"] = y_test.values

    score_components: dict[str, np.ndarray] = {}

    for model_key, pred_values in predictions.items():
        pred_col = f"{model_key}_prediction"
        risk_results[pred_col] = pred_values

    for model_key, raw_values in raw_scores.items():
        model_label = model_registry[model_key].display_name
        norm_values = scorer.fit_transform(np.asarray(raw_values).reshape(-1, 1)).flatten()
        score_components[model_key] = norm_values
        score_col = f"{model_key}_score"
        risk_results[score_col] = norm_values

    weighted_scores = np.zeros(len(risk_results), dtype=float)
    for _, row in weights_df.iterrows():
        model_key = row["Model_Key"]
        weighted_scores += float(row["Weight"]) * score_components[model_key]

    risk_results["behavioral_risk_score"] = weighted_scores
    risk_results["risk_category"] = risk_results["behavioral_risk_score"].apply(categorize_risk)

    risk_results = risk_results.sort_values(by="behavioral_risk_score", ascending=False).reset_index(drop=True)

    return {
        "risk_results": risk_results,
        "weights": weights_df,
    }

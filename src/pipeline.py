from __future__ import annotations

from pathlib import Path
from typing import Any

from src.data_cleaning import clean_data
from src.preprocessing import preprocess_data
from src.scoring import build_dynamic_risk_scores, compute_dynamic_weights
from src.training import train_selected_models
from src.utils import ensure_output_dir


def run_pipeline(dataset_path: Path, selected_model_keys: list[str], output_dir: Path) -> dict[str, Any]:
    output_dir = ensure_output_dir(output_dir)

    # Step 1: Data cleaning
    df_clean = clean_data(str(dataset_path))
    df_clean.to_csv(output_dir / "cleaned_selected_dataset.csv", index=False)

    # Step 2: Preprocessing and feature engineering
    prep = preprocess_data(df_clean)
    prep["df_model"].to_csv(output_dir / "preprocessed_behavior_data.csv", index=False)
    prep["X"].to_csv(output_dir / "preprocessed_behavior_features_scaled.csv", index=False)
    prep["y"].to_csv(output_dir / "target_risk_label.csv", index=False)

    # Step 3: Dynamic model training and evaluation
    group_values = None
    if prep.get("group_col") is not None:
        group_values = prep["df_processed_full"][prep["group_col"]]

    training = train_selected_models(prep["X"], prep["y"], selected_model_keys, group_col=group_values)
    results_summary = training["results_summary"]
    results_summary.to_csv(output_dir / "selected_model_comparison_results.csv", index=False)

    if not training["train_results_summary"].empty:
        training["train_results_summary"].to_csv(output_dir / "selected_model_train_results.csv", index=False)
    if not training["cv_results_summary"].empty:
        training["cv_results_summary"].to_csv(output_dir / "selected_model_cv_results.csv", index=False)

    # Step 4: Dynamic model weighting and risk scoring
    weights_df = compute_dynamic_weights(results_summary)
    weights_df.to_csv(output_dir / "selected_model_weights.csv", index=False)

    scoring = build_dynamic_risk_scores(
        df_dashboard=prep["df_dashboard"],
        X_test=training["X_test"],
        y_test=training["y_test"],
        predictions=training["predictions"],
        raw_scores=training["raw_scores"],
        weights_df=weights_df,
    )
    risk_results = scoring["risk_results"]
    risk_results.to_csv(output_dir / "selected_behavioral_risk_results.csv", index=False)

    feature_importance = training["feature_importance"]
    if not feature_importance.empty:
        feature_importance.to_csv(output_dir / "feature_importance.csv", index=False)

    return {
        "dataset_path": dataset_path,
        "selected_models": selected_model_keys,
        "results_summary": results_summary,
        "train_results_summary": training["train_results_summary"],
        "cv_results_summary": training["cv_results_summary"],
        "weights": weights_df,
        "risk_results": risk_results,
        "feature_importance": feature_importance,
    }

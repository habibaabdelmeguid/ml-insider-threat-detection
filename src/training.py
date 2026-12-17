from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.metrics import make_scorer
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.models import get_binary_predictions, get_model_registry, get_score_values


def train_selected_models(
    X_scaled: pd.DataFrame,
    y: pd.Series,
    selected_model_keys: list[str],
    group_col: pd.Series | None = None,
) -> dict[str, Any]:
    if not selected_model_keys:
        raise ValueError("At least one model must be selected.")

    model_registry = get_model_registry()
    unknown = [m for m in selected_model_keys if m not in model_registry]
    if unknown:
        raise ValueError(f"Unknown model keys: {unknown}")

    # Split before fitting any preprocessing to prevent leakage.
    if group_col is not None and group_col.nunique(dropna=True) > 1:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, test_idx = next(splitter.split(X_scaled, y, groups=group_col))
        X_train_raw = X_scaled.iloc[train_idx].copy()
        X_test_raw = X_scaled.iloc[test_idx].copy()
        y_train = y.iloc[train_idx].copy()
        y_test = y.iloc[test_idx].copy()
        split_method = "group"
    else:
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X_scaled,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y,
        )
        split_method = "stratified"

    # Fit preprocessing on the training fold only.
    numeric_cols = [c for c in X_train_raw.columns if pd.api.types.is_numeric_dtype(X_train_raw[c])]
    categorical_cols = [c for c in X_train_raw.columns if c not in numeric_cols]

    transformers = []
    if numeric_cols:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            )
        )
    if categorical_cols:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_cols,
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)
    X_train = pd.DataFrame(
        preprocessor.fit_transform(X_train_raw),
        columns=preprocessor.get_feature_names_out(),
        index=X_train_raw.index,
    )
    X_test = pd.DataFrame(
        preprocessor.transform(X_test_raw),
        columns=preprocessor.get_feature_names_out(),
        index=X_test_raw.index,
    )

    metrics_rows: list[dict[str, float | str]] = []
    predictions: dict[str, np.ndarray] = {}
    raw_scores: dict[str, np.ndarray] = {}
    trained_models: dict[str, Any] = {}
    feature_importance_frames: list[pd.DataFrame] = []
    train_metrics_rows: list[dict[str, float | str]] = []

    for model_key in selected_model_keys:
        spec = model_registry[model_key]
        model = spec.factory()

        if spec.model_type == "supervised":
            model.fit(X_train, y_train)
        else:
            model.fit(X_train)

        y_pred = get_binary_predictions(model, spec.model_type, X_test)
        model_score = get_score_values(model, spec.model_type, X_test)
        y_pred_train = get_binary_predictions(model, spec.model_type, X_train)

        predictions[model_key] = np.asarray(y_pred)
        raw_scores[model_key] = np.asarray(model_score)
        trained_models[model_key] = model

        train_metrics_rows.append(
            {
                "Model_Key": model_key,
                "Model": spec.display_name,
                "Accuracy": accuracy_score(y_train, y_pred_train),
                "Precision": precision_score(y_train, y_pred_train, zero_division=0),
                "Recall": recall_score(y_train, y_pred_train, zero_division=0),
                "F1_Score": f1_score(y_train, y_pred_train, zero_division=0),
            }
        )

        metrics_rows.append(
            {
                "Model_Key": model_key,
                "Model": spec.display_name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, zero_division=0),
                "Recall": recall_score(y_test, y_pred, zero_division=0),
                "F1_Score": f1_score(y_test, y_pred, zero_division=0),
            }
        )

        print(f"\n=== {spec.display_name} ({split_method} split) ===")
        print("Confusion matrix - train:")
        print(confusion_matrix(y_train, y_pred_train))
        print("Classification report - train:")
        print(classification_report(y_train, y_pred_train, zero_division=0))
        print("Confusion matrix - test:")
        print(confusion_matrix(y_test, y_pred))
        print("Classification report - test:")
        print(classification_report(y_test, y_pred, zero_division=0))

        if hasattr(model, "feature_importances_"):
            fi_df = pd.DataFrame(
                {
                    "Model_Key": model_key,
                    "Model": spec.display_name,
                    "Feature": X_train.columns,
                    "Importance": model.feature_importances_,
                }
            )
            fi_df = fi_df.sort_values(by="Importance", ascending=False)
            feature_importance_frames.append(fi_df)

    results_summary = pd.DataFrame(metrics_rows).sort_values(by="F1_Score", ascending=False).reset_index(drop=True)
    train_results_summary = pd.DataFrame(train_metrics_rows).sort_values(by="F1_Score", ascending=False).reset_index(drop=True)
    feature_importance = (
        pd.concat(feature_importance_frames, ignore_index=True)
        if feature_importance_frames
        else pd.DataFrame(columns=["Model_Key", "Model", "Feature", "Importance"])
    )

    # Cross-validation on the training fold only for a secondary overfitting check.
    cv_results: list[dict[str, float | str]] = []
    min_class_count = int(y_train.value_counts().min()) if not y_train.empty else 0
    cv_folds = min(3, min_class_count) if min_class_count >= 2 else 0
    if cv_folds >= 2:
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        scoring = {
            "f1": make_scorer(f1_score, average="weighted", zero_division=0),
            "accuracy": "accuracy",
            "precision": make_scorer(precision_score, average="weighted", zero_division=0),
            "recall": make_scorer(recall_score, average="weighted", zero_division=0),
        }
        for model_key in selected_model_keys:
            spec = model_registry[model_key]
            model = spec.factory()
            pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])
            scores = cross_validate(
                pipeline,
                X_train_raw,
                y_train,
                cv=cv,
                scoring=scoring,
                n_jobs=None,
                error_score="raise",
            )
            cv_results.append(
                {
                    "Model_Key": model_key,
                    "Model": spec.display_name,
                    "Accuracy": float(np.mean(scores["test_accuracy"])),
                    "Precision": float(np.mean(scores["test_precision"])),
                    "Recall": float(np.mean(scores["test_recall"])),
                    "F1_Score": float(np.mean(scores["test_f1"])),
                }
            )
    cv_results_summary = pd.DataFrame(cv_results)

    for row in results_summary.itertuples(index=False):
        if float(row.F1_Score) >= 0.9999:
            print(f"WARNING: {row.Model} achieved an almost perfect test F1-score ({row.F1_Score:.4f}). Check for leakage or an easy-separating dataset.")

    for row in results_summary.itertuples(index=False):
        train_row = train_results_summary[train_results_summary["Model_Key"] == row.Model_Key]
        if not train_row.empty:
            train_f1 = float(train_row.iloc[0]["F1_Score"])
            if train_f1 - float(row.F1_Score) > 0.15:
                print(f"WARNING: {row.Model} shows a train-test F1 gap of {train_f1 - float(row.F1_Score):.4f}, which suggests overfitting.")

    # Explicitly compare RF and DT predictions to verify there is no accidental reuse.
    if "random_forest" in predictions and "decision_tree" in predictions:
        rf_model = trained_models["random_forest"]
        dt_model = trained_models["decision_tree"]
        y_pred_rf = predictions["random_forest"]
        y_pred_dt = predictions["decision_tree"]
        are_identical = bool(np.array_equal(y_pred_rf, y_pred_dt))
        diff_count = int(np.sum(y_pred_rf != y_pred_dt))
        rf_model_id = id(rf_model)
        dt_model_id = id(dt_model)

        print("\n=== Random Forest vs Decision Tree Prediction Comparison ===")
        print(f"Random Forest model instance id: {rf_model_id}")
        print(f"Decision Tree model instance id: {dt_model_id}")
        print(f"Random Forest model class: {rf_model.__class__.__name__}")
        print(f"Decision Tree model class: {dt_model.__class__.__name__}")
        print(f"y_pred_rf and y_pred_dt identical: {are_identical}")
        print(f"Different predictions count: {diff_count} / {len(y_pred_rf)}")

        print("\nRandom Forest confusion matrix (test):")
        print(confusion_matrix(y_test, y_pred_rf))
        print("Random Forest classification report (test):")
        print(classification_report(y_test, y_pred_rf, zero_division=0))

        print("\nDecision Tree confusion matrix (test):")
        print(confusion_matrix(y_test, y_pred_dt))
        print("Decision Tree classification report (test):")
        print(classification_report(y_test, y_pred_dt, zero_division=0))

        # Verify metrics table rows are built from the correct prediction arrays.
        rf_row = results_summary[results_summary["Model_Key"] == "random_forest"]
        dt_row = results_summary[results_summary["Model_Key"] == "decision_tree"]
        if not rf_row.empty and not dt_row.empty:
            rf_f1_from_row = float(rf_row.iloc[0]["F1_Score"])
            dt_f1_from_row = float(dt_row.iloc[0]["F1_Score"])
            rf_f1_from_pred = float(f1_score(y_test, y_pred_rf, zero_division=0))
            dt_f1_from_pred = float(f1_score(y_test, y_pred_dt, zero_division=0))
            print("\nMetrics row verification:")
            print(f"RF row F1 = {rf_f1_from_row:.6f}, RF pred F1 = {rf_f1_from_pred:.6f}")
            print(f"DT row F1 = {dt_f1_from_row:.6f}, DT pred F1 = {dt_f1_from_pred:.6f}")

    return {
        "X_train": X_train,
        "X_test": X_test,
        "X_train_raw": X_train_raw,
        "X_test_raw": X_test_raw,
        "y_train": y_train.reset_index(drop=True),
        "y_test": y_test.reset_index(drop=True),
        "results_summary": results_summary,
        "train_results_summary": train_results_summary,
        "cv_results_summary": cv_results_summary,
        "predictions": predictions,
        "raw_scores": raw_scores,
        "trained_models": trained_models,
        "feature_importance": feature_importance,
        "preprocessor": preprocessor,
        "split_method": split_method,
    }

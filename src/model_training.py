from typing import Any
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix


def train_models(X_scaled: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Logistic Regression
    log_model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )
    log_model.fit(X_train, y_train)
    y_pred_log = log_model.predict(X_test)
    y_prob_log = log_model.predict_proba(X_test)[:, 1]

    # Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    y_pred_rf = rf_model.predict(X_test)
    y_prob_rf = rf_model.predict_proba(X_test)[:, 1]

    # Isolation Forest
    iso_model = IsolationForest(
        n_estimators=200,
        contamination=0.1,
        random_state=42
    )
    iso_model.fit(X_train)

    iso_raw_pred = iso_model.predict(X_test)  # 1 normal, -1 anomaly
    y_pred_iso = np.where(iso_raw_pred == -1, 1, 0)

    iso_raw_score = iso_model.decision_function(X_test)
    iso_score = -iso_raw_score  # higher = riskier

    results_summary = pd.DataFrame({
        "Model": ["Logistic Regression", "Random Forest", "Isolation Forest"],
        "Accuracy": [
            accuracy_score(y_test, y_pred_log),
            accuracy_score(y_test, y_pred_rf),
            accuracy_score(y_test, y_pred_iso)
        ],
        "Precision": [
            precision_score(y_test, y_pred_log, zero_division=0),
            precision_score(y_test, y_pred_rf, zero_division=0),
            precision_score(y_test, y_pred_iso, zero_division=0)
        ],
        "Recall": [
            recall_score(y_test, y_pred_log, zero_division=0),
            recall_score(y_test, y_pred_rf, zero_division=0),
            recall_score(y_test, y_pred_iso, zero_division=0)
        ],
        "F1_Score": [
            f1_score(y_test, y_pred_log, zero_division=0),
            f1_score(y_test, y_pred_rf, zero_division=0),
            f1_score(y_test, y_pred_iso, zero_division=0)
        ]
    })

    feature_importance = pd.DataFrame({
        "Feature": X_train.columns,
        "Importance": rf_model.feature_importances_
    }).sort_values(by="Importance", ascending=False)

    print("\n=== Logistic Regression ===")
    print(classification_report(y_test, y_pred_log, zero_division=0))
    print(confusion_matrix(y_test, y_pred_log))

    print("\n=== Random Forest ===")
    print(classification_report(y_test, y_pred_rf, zero_division=0))
    print(confusion_matrix(y_test, y_pred_rf))

    print("\n=== Isolation Forest ===")
    print(classification_report(y_test, y_pred_iso, zero_division=0))
    print(confusion_matrix(y_test, y_pred_iso))

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train.reset_index(drop=True),
        "y_test": y_test.reset_index(drop=True),
        "log_model": log_model,
        "rf_model": rf_model,
        "iso_model": iso_model,
        "y_pred_log": y_pred_log,
        "y_pred_rf": y_pred_rf,
        "y_pred_iso": y_pred_iso,
        "y_prob_log": y_prob_log,
        "y_prob_rf": y_prob_rf,
        "iso_score": iso_score,
        "results_summary": results_summary,
        "feature_importance": feature_importance,
    }
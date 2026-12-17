from typing import Any
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def build_risk_scores(
    df_dashboard: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_pred_log,
    y_pred_rf,
    y_pred_iso,
    y_prob_log,
    y_prob_rf,
    iso_score
) -> pd.DataFrame:
    score_scaler = MinMaxScaler()

    log_score_norm = score_scaler.fit_transform(y_prob_log.reshape(-1, 1)).flatten()
    rf_score_norm = score_scaler.fit_transform(y_prob_rf.reshape(-1, 1)).flatten()
    iso_score_norm = score_scaler.fit_transform(iso_score.reshape(-1, 1)).flatten()

    behavioral_risk_score = (
        0.5 * rf_score_norm +
        0.3 * log_score_norm +
        0.2 * iso_score_norm
    )

    def categorize_risk(score: float) -> str:
        if score < 0.30:
            return "Low"
        elif score < 0.70:
            return "Medium"
        return "High"

    risk_category = [categorize_risk(score) for score in behavioral_risk_score]

    # Bring back dashboard-friendly fields for the test rows
    if not df_dashboard.empty:
        dashboard_test = df_dashboard.loc[X_test.index].copy()
    else:
        dashboard_test = pd.DataFrame(index=X_test.index)

    risk_results = dashboard_test.copy()
    risk_results["actual_risk_label"] = y_test.values
    risk_results["logistic_prediction"] = y_pred_log
    risk_results["random_forest_prediction"] = y_pred_rf
    risk_results["isolation_forest_prediction"] = y_pred_iso
    risk_results["logistic_score"] = log_score_norm
    risk_results["random_forest_score"] = rf_score_norm
    risk_results["isolation_forest_score"] = iso_score_norm
    risk_results["behavioral_risk_score"] = behavioral_risk_score
    risk_results["risk_category"] = risk_category

    risk_results = risk_results.sort_values(by="behavioral_risk_score", ascending=False).reset_index(drop=True)
    return risk_results
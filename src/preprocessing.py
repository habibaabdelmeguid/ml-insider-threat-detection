from typing import Any

import pandas as pd


def preprocess_data(df: pd.DataFrame) -> dict[str, Any]:
    df = df.copy()

    # Detect important columns
    timestamp_candidates = [c for c in df.columns if "time" in c or "date" in c or "stamp" in c]
    user_candidates = [
        c
        for c in df.columns
        if c in {"user", "user_id", "userid"}
        or c.endswith("_user_id")
        or c.endswith("_userid")
    ]
    api_candidates = [
        c
        for c in df.columns
        if c in {"api_id", "api_name", "endpoint", "resource"}
        or c.endswith("_api_id")
        or c.endswith("_endpoint")
        or c.endswith("_resource")
    ]
    label_candidates = [c for c in df.columns if "behavior_type" in c or "label" in c or "anomaly" in c or "class" in c]
    role_candidates = [c for c in df.columns if "role" in c]

    timestamp_col = timestamp_candidates[0] if timestamp_candidates else None
    user_col = user_candidates[0] if user_candidates else None
    api_col = api_candidates[0] if api_candidates else None
    label_col = label_candidates[0] if label_candidates else None
    role_col = role_candidates[0] if role_candidates else None

    print("Detected columns:")
    print("timestamp_col =", timestamp_col)
    print("user_col =", user_col)
    print("api_col =", api_col)
    print("label_col =", label_col)
    print("role_col =", role_col)

    # Keep dashboard-friendly columns separately
    dashboard_cols = []
    for c in [user_col, role_col, timestamp_col]:
        if c is not None and c in df.columns:
            dashboard_cols.append(c)

    dashboard_cols = list(dict.fromkeys(dashboard_cols))
    df_dashboard = df[dashboard_cols].copy() if dashboard_cols else pd.DataFrame(index=df.index)

    # Temporal feature extraction
    if timestamp_col is not None:
        df["hour"] = df[timestamp_col].dt.hour
        df["day"] = df[timestamp_col].dt.day
        df["month"] = df[timestamp_col].dt.month
        df["weekday"] = df[timestamp_col].dt.weekday
        df["is_weekend"] = df["weekday"].isin([5, 6]).astype(int)
        df["is_off_hours"] = ((df["hour"] < 8) | (df["hour"] > 18)).astype(int)

    # Target variable construction
    if label_col is not None:
        df[label_col] = df[label_col].astype(str).str.strip().str.lower()
        normal_values = {"normal", "benign", "legit", "legitimate", "regular", "none"}
        df["risk_label"] = df[label_col].apply(lambda x: 0 if x in normal_values else 1)
    else:
        raise ValueError("No label-like column detected. Supervised models need a target variable.")

    # Drop columns not suitable for modeling and explicitly remove leakage/identifier fields.
    drop_cols = []
    if timestamp_col is not None:
        drop_cols.append(timestamp_col)
    if label_col is not None:
        drop_cols.append(label_col)

    leakage_keywords = (
        "risk_label",
        "behavior_type",
        "anomaly",
        "class",
        "target",
        "label",
        "prediction",
        "score",
        "risk_category",
        "behavioral_risk_score",
    )
    leakage_like_cols = [
        c
        for c in df.columns
        if c != "risk_label" and (c == "behavior" or any(keyword in c for keyword in leakage_keywords))
    ]
    drop_cols.extend(leakage_like_cols)

    # Drop aggregate/provenance columns that are too easy to overfit and do not generalize well.
    aggregate_like_cols = [
        c
        for c in df.columns
        if c.startswith("num_") or c in {"source"}
    ]
    drop_cols.extend(aggregate_like_cols)

    id_like_cols = [
        c
        for c in df.columns
        if c == "id"
        or c.endswith("_id")
        or c in {"session_id", "request_id", "user_id"}
        or c.startswith("unnamed")
    ]
    drop_cols.extend(id_like_cols)
    drop_cols = list(dict.fromkeys([c for c in drop_cols if c in df.columns]))

    print("Leakage-like columns dropped:", sorted(leakage_like_cols))
    print("Aggregate-like columns dropped:", sorted(aggregate_like_cols))
    print("Identifier-like columns dropped:", sorted(id_like_cols))
    print("Final drop columns:", sorted(drop_cols))

    df_model = df.drop(columns=drop_cols).copy()

    # Split X and y without fitting any encoders/scalers yet.
    X = df_model.drop(columns=["risk_label"])
    y = df_model["risk_label"]

    numeric_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    group_col = user_col if user_col is not None and user_col in df.columns else None

    return {
        "df_processed_full": df,
        "df_dashboard": df_dashboard.reset_index(drop=True),
        "df_model": df_model,
        "X": X,
        "y": y.reset_index(drop=True),
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "drop_cols": drop_cols,
        "timestamp_col": timestamp_col,
        "user_col": user_col,
        "role_col": role_col,
        "group_col": group_col,
    }
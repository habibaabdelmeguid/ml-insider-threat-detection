import pandas as pd


def clean_data(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path)

    print("Initial shape:", df.shape)
    print("Initial columns:", df.columns.tolist())

    # Standardize column names
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
    )

    # Remove duplicates
    before_rows = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    after_rows = len(df)
    print(f"Duplicates removed: {before_rows - after_rows}")

    # Handle missing values
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                mode_val = df[col].mode(dropna=True)
                fill_val = mode_val.iloc[0] if not mode_val.empty else "unknown"
                df[col] = df[col].fillna(fill_val)

    # Convert timestamp/date columns
    timestamp_cols = [c for c in df.columns if "time" in c or "date" in c or "stamp" in c]
    for col in timestamp_cols:
        df[col] = pd.to_datetime(df[col], errors="coerce")

        if df[col].isnull().sum() > 0:
            valid_times = df[col].dropna().sort_values()
            if len(valid_times) > 0:
                replacement_time = valid_times.iloc[len(valid_times) // 2]
                df[col] = df[col].fillna(replacement_time)

    # Remove obviously invalid numeric values
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
    for col in numeric_cols:
        df = df[df[col] >= 0]

    df = df.reset_index(drop=True)

    print("Cleaned shape:", df.shape)
    print("Cleaned columns:", df.columns.tolist())

    return df
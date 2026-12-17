from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


def normalize_col_name(name: str) -> str:
    return (
        str(name)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
        .replace("(", "")
        .replace(")", "")
    )


def find_col(df: pd.DataFrame, aliases: Iterable[str]) -> str | None:
    normalized_to_actual = {normalize_col_name(col): col for col in df.columns}
    for alias in aliases:
        normalized_alias = normalize_col_name(alias)
        if normalized_alias in normalized_to_actual:
            return normalized_to_actual[normalized_alias]
    return None


def ensure_output_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def categorize_risk(score: float) -> str:
    if score < 0.30:
        return "Low"
    if score < 0.70:
        return "Medium"
    return "High"


def list_csv_files(path: Path) -> list[Path]:
    if not path.exists():
        return []
    return sorted(path.glob("*.csv"))

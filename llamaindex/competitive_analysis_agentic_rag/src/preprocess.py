import re
from pathlib import Path
from typing import List

import pandas as pd

REQUIRED_COLUMNS: List[str] = [
    "competitor_name",
    "product_description",
    "marketing_strategy",
    "financial_summary",
    "last_updated",
]


def _normalize_col_name(col: str) -> str:
    col = col.strip().lower()
    col = re.sub(r"[^a-z0-9]+", "_", col)
    col = re.sub(r"_+", "_", col).strip("_")
    return col


def _sanitize_text(val) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)) or pd.isna(val):
        return ""
    s = str(val)
    s = re.sub(r"[\x00-\x1F\x7F]", " ", s)  # remove control chars
    s = re.sub(r"\s+", " ", s).strip()      # normalize whitespace
    return s


def load_and_clean_csv(csv_path: str = "data/competitors.csv") -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found at: {path.resolve()}")

    df = pd.read_csv(path)

    # normalize column names
    df.columns = [_normalize_col_name(c) for c in df.columns]

    # validate schema
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"CSV is missing required columns: {missing}. "
            f"Found columns: {list(df.columns)}"
        )

    # keep required columns only
    df = df[REQUIRED_COLUMNS].copy()

    # sanitize values
    for col in df.columns:
        df[col] = df[col].apply(_sanitize_text)

    # require competitor_name
    df = df[df["competitor_name"].str.len() > 0].reset_index(drop=True)

    return df
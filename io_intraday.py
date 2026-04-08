import pandas as pd

def read_intraday_csv(path: str) -> pd.DataFrame:
    """Read intraday OHLCV data from csv."""
    df = pd.read_csv(path)

    if "Datetime" not in df.columns:
        raise ValueError("expected a Datetime column")

    dt = pd.to_datetime(df["Datetime"], errors="coerce", utc=True)
    if dt.isna().any():
        raise ValueError("Datetime column contains unparsable values")

    df["Datetime"] = dt.dt.tz_convert("America/New_York")
    df = df.sort_values("Datetime").reset_index(drop=True)

    numeric_cols = [
        c
        for c in [
            "Open",
            "High",
            "Low",
            "Close",
            "Volume",
            "Dividends",
            "Stock Splits",
            "Capital Gains",
        ]
        if c in df.columns
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in ["Dividends", "Stock Splits", "Capital Gains"]:
        if col not in df.columns:
            df[col] = 0.0

    df["date"] = df["Datetime"].dt.date
    return df

import pandas as pd

def summary_stats(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Return summary statistics for selected columns."""
    out = pd.DataFrame(index=columns)
    out["n"] = df[columns].count()
    out["mean"] = df[columns].mean()
    out["sd"] = df[columns].std()
    out["skew"] = df[columns].skew()
    out["ex_kurt"] = df[columns].kurt()
    out["min"] = df[columns].min()
    out["median"] = df[columns].median()
    out["max"] = df[columns].max()
    return out


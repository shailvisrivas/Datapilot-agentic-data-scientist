import json
import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def profile_data(df: pd.DataFrame, target: str) -> dict:
    task_type = "classification" if df[target].nunique() <= 10 else "regression"

    return {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "target": target,
        "task_type": task_type,
        "column_types": df.dtypes.astype(str).to_dict(),
        "missing_count": df.isna().sum().to_dict(),
        "missing_percent": (df.isna().mean() * 100).round(1).to_dict(),
        "unique_counts": df.nunique().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_summary": df.describe().round(2).to_dict(),
    }


if __name__ == "__main__":
    df = load_data("data/titanic.csv")
    report = profile_data(df, target="survived")
    print(json.dumps(report, indent=2, default=str))
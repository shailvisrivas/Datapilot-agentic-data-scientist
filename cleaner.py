import pandas as pd
from pydantic import BaseModel


class CleaningPlan(BaseModel):
    drop_columns: list[str]
    impute_median: list[str]
    impute_mode: list[str]
    drop_duplicates: bool
    summary: str


def validate_plan(plan: CleaningPlan, df: pd.DataFrame, target: str) -> CleaningPlan:
    """Guardrail: never trust the LLM blindly."""
    valid = set(df.columns)
    plan.drop_columns = [c for c in plan.drop_columns if c in valid and c != target]
    keep = lambda cols: [
        c for c in cols if c in valid and c != target and c not in plan.drop_columns
    ]
    plan.impute_median = keep(plan.impute_median)
    plan.impute_mode = keep(plan.impute_mode)
    return plan


def apply_plan(df: pd.DataFrame, plan: CleaningPlan, target: str) -> pd.DataFrame:
    out = df.drop(columns=plan.drop_columns)
    out = out.dropna(subset=[target])
    if plan.drop_duplicates:
        out = out.drop_duplicates()
    return out
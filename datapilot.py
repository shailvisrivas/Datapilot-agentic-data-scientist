import json
import os

import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types

from cleaner import CleaningPlan, apply_plan, validate_plan
from critic import critic_report
from modeler import permutation_check, train_and_compare
from profiler import load_data, profile_data

load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

MODEL = "gemini-3.1-flash-lite"
MAX_STEPS = 5

SYSTEM = (
    "You are the Profiler agent of DataPilot, an expert data scientist. "
    "Always inspect the dataset with your tools before answering. Never guess."
)


def analyze(df: pd.DataFrame, target_column: str) -> str:
    """Profiler agent: the LLM inspects the data with a tool and writes an analysis."""

    def get_profile(target: str) -> str:
        """Returns a statistical profile of the loaded dataset: row count, column types,
        missing values, unique counts, duplicate rows and a numeric summary.

        Args:
            target: Name of the column we want to predict.
        """
        return json.dumps(profile_data(df, target), default=str)

    question = (
        f"I want to predict the column '{target_column}'. Inspect the dataset, then give me: "
        "1) key findings, 2) columns to drop and why (watch for data leakage), "
        "3) how to handle missing values, 4) any other cleaning steps."
    )
    response = client.models.generate_content(
        model=MODEL,
        contents=question,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM,
            tools=[get_profile],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                maximum_remote_calls=MAX_STEPS
            ),
        ),
    )
    return response.text


def make_plan(analysis: str) -> CleaningPlan:
    response = client.models.generate_content(
        model=MODEL,
        contents=(
            "Convert this analysis into a cleaning plan. Only use column names "
            "that appear in the analysis. Set drop_duplicates to true only if "
            "the analysis is confident they are errors.\n\n" + analysis
        ),
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=CleaningPlan,
        ),
    )
    return response.parsed


def propose(df: pd.DataFrame, target: str):
    """Step 1: analyze the data and propose a cleaning plan (nothing is changed yet)."""
    analysis = analyze(df, target)
    plan = validate_plan(make_plan(analysis), df, target)
    return analysis, plan


def execute(df: pd.DataFrame, target: str, plan: CleaningPlan):
    """Step 2: after approval, clean the data, train models, run the critic."""
    clean_df = apply_plan(df, plan, target)
    results = train_and_compare(clean_df, target)

    models = {k: v for k, v in results.items() if not k.startswith("Baseline")}
    best_name = max(models, key=lambda k: models[k]["cv_accuracy"])
    perm = permutation_check(clean_df, target, best_name)

    report = critic_report(clean_df, target, results, perm)
    return clean_df, results, report


if __name__ == "__main__":
    df = load_data("data/titanic.csv")
    target = "survived"

    analysis, plan = propose(df, target)
    print(analysis)
    print("\n--- CLEANING PLAN ---")
    print(plan.model_dump_json(indent=2))

    if input("\nApply this plan and train models? (y/n): ").strip().lower() == "y":
        clean_df, results, report = execute(df, target, plan)
        print("\n--- MODEL RESULTS ---")
        for name, r in results.items():
            print(f"{name:28s} cv={r['cv_accuracy']}  test={r['test_accuracy']}")
        print("\n--- CRITIC ---")
        print(report)
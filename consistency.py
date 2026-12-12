from collections import Counter

import pandas as pd

from datapilot import propose


def consistency_check(df: pd.DataFrame, target: str, runs: int = 3, must_drop: set = None):
    drop_counts = Counter()
    dup_votes = 0
    caught = 0
    for _ in range(runs):
        _, plan = propose(df, target)
        drop_counts.update(plan.drop_columns)
        dup_votes += int(plan.drop_duplicates)
        if must_drop and must_drop <= set(plan.drop_columns):
            caught += 1
    return {
        "runs": runs,
        "column_drop_votes": {c: f"{n}/{runs}" for c, n in drop_counts.most_common()},
        "drop_duplicates_votes": f"{dup_votes}/{runs}",
        "ground_truth_caught": f"{caught}/{runs}" if must_drop else "n/a",
    }


if __name__ == "__main__":
    df = pd.read_csv("data/titanic.csv")
    print(consistency_check(df, "survived", runs=3, must_drop={"alive"}))
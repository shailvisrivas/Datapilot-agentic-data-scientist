import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

LEAK_THRESHOLD = 0.95   # one column alone this accurate = suspicious


def single_feature_leakage(df: pd.DataFrame, target: str) -> dict:
    """Train a tiny tree on each column alone. If one column predicts the
    target almost perfectly, it is probably leaking it."""
    suspects = {}
    y = df[target]
    for col in df.columns.drop(target):
        x = df[[col]].copy()
        if not pd.api.types.is_numeric_dtype(x[col]):
            x[col] = x[col].astype("category").cat.codes
        x = x.fillna(-1)
        tree = DecisionTreeClassifier(max_depth=3, random_state=42)
        score = cross_val_score(tree, x, y, cv=5, scoring="accuracy").mean()
        if score >= LEAK_THRESHOLD:
            suspects[col] = round(float(score), 3)
    return suspects


def critic_report(df: pd.DataFrame, target: str, results: dict, perm: dict = None) -> dict:
    issues, notes = [], []

    for col, score in single_feature_leakage(df, target).items():
        issues.append(
            f"Possible leakage: '{col}' alone predicts '{target}' with {score:.0%} accuracy."
        )

    baseline = results["Baseline (most frequent)"]["cv_accuracy"]
    models = {k: v for k, v in results.items() if not k.startswith("Baseline")}
    best_name = max(models, key=lambda k: models[k]["cv_accuracy"])
    best = models[best_name]

    if best["cv_accuracy"] - baseline < 0.05:
        issues.append("Best model is less than 5 points better than the baseline.")
    if abs(best["cv_accuracy"] - best["test_accuracy"]) > 0.05:
        issues.append("CV and test accuracy differ by more than 5 points: possible overfitting.")

    if perm is not None:
        if perm["p_value"] > 0.05:
            issues.append(
                f"Permutation test: the best model's score could plausibly be luck "
                f"(p = {perm['p_value']})."
            )
        else:
            notes.append(
                f"Permutation test passed: real score {perm['real_score']} vs "
                f"{perm['shuffled_mean']} on shuffled targets (p = {perm['p_value']})."
            )

    if len(df) < 500:
        notes.append("Small dataset: results may be unstable.")
    if df[target].value_counts(normalize=True).max() > 0.75:
        notes.append("Imbalanced target: accuracy can be misleading, check recall and F1.")

    return {
        "passed": not issues,
        "best_model": best_name,
        "issues": issues,
        "notes": notes,
        "permutation": perm,
    }


if __name__ == "__main__":
    from modeler import train_and_compare

    # Demo 1: raw data still contains 'alive'. Can the critic catch it?
    raw = pd.read_csv("data/titanic.csv")
    print("RAW data leakage check:", single_feature_leakage(raw, "survived"))

    # Demo 2: full report on the cleaned data
    clean = pd.read_csv("data/titanic_clean.csv")
    results = train_and_compare(clean, "survived")
    print(critic_report(clean, "survived", results))
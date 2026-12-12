import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    permutation_test_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _prepare(df: pd.DataFrame, target: str):
    y = df[target]
    X = df.drop(columns=[target])

    X = X.astype({c: int for c in X.select_dtypes("bool").columns})
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    X[categorical] = X[categorical].astype(object)

    prep = ColumnTransformer(
        [
            (
                "num",
                Pipeline([
                    ("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                ]),
                numeric,
            ),
            (
                "cat",
                Pipeline([
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]),
                categorical,
            ),
        ]
    )

    models = {
        "Baseline (most frequent)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }
    return X, y, prep, models


def train_and_compare(df: pd.DataFrame, target: str) -> dict:
    X, y, prep, models = _prepare(df, target)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results = {}
    for name, model in models.items():
        pipe = Pipeline([("prep", prep), ("model", model)])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
        pipe.fit(X_train, y_train)
        results[name] = {
            "cv_accuracy": round(float(scores.mean()), 3),
            "test_accuracy": round(float(pipe.score(X_test, y_test)), 3),
        }
    return results


def permutation_check(
    df: pd.DataFrame, target: str, model_name: str, n_permutations: int = 30
) -> dict:
    """Shuffle the target many times and see how often luck matches the real score."""
    X, y, prep, models = _prepare(df, target)
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    pipe = Pipeline([("prep", prep), ("model", models[model_name])])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    score, perm_scores, p_value = permutation_test_score(
        pipe,
        X_train,
        y_train,
        scoring="accuracy",
        cv=cv,
        n_permutations=n_permutations,
        random_state=42,
        n_jobs=-1,
    )
    return {
        "model": model_name,
        "real_score": round(float(score), 3),
        "shuffled_mean": round(float(perm_scores.mean()), 3),
        "shuffled_max": round(float(perm_scores.max()), 3),
        "p_value": round(float(p_value), 3),
        "n_permutations": n_permutations,
    }


if __name__ == "__main__":
    df = pd.read_csv("data/titanic_clean.csv")
    for name, r in train_and_compare(df, "survived").items():
        print(f"{name:28s} cv={r['cv_accuracy']}  test={r['test_accuracy']}")
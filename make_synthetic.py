import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 2000

# --- Real signal: churn depends on tenure, support calls, price and contract ---
tenure = rng.integers(1, 73, n)
contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.20])
monthly = np.round(rng.normal(70, 20, n).clip(20, 150), 2)
support = rng.poisson(2, n)
age = rng.integers(18, 80, n)          # pure noise: has NO effect on churn

contract_effect = np.select(
    [contract == "Month-to-month", contract == "One year"], [1.0, -0.3], default=-1.0
)
logit = -0.8 - 0.04 * (tenure - 24) + 0.35 * (support - 2) + 0.015 * (monthly - 70) + contract_effect
churn = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

df = pd.DataFrame({
    "customer_id": [f"C{i:04d}" for i in range(1, n + 1)],       # TRAP 1: ID column
    "age": age,
    "tenure_months": tenure,
    "tenure_years": np.round(tenure / 12, 2),                    # TRAP 2: redundant copy
    "contract_type": contract,
    "contract_code": pd.Series(contract).map(                    # TRAP 3: redundant copy
        {"Month-to-month": 0, "One year": 1, "Two year": 2}
    ).values,
    "monthly_charge": monthly,
    "support_calls": support,
    "income": np.round(rng.normal(55000, 15000, n), 0),
    "last_complaint_days": rng.integers(1, 365, n).astype(float),
    "account_closed": np.where(churn == 1, "yes", "no"),         # TRAP 4: leakage
    "churn": churn,
})

df.loc[rng.random(n) < 0.20, "income"] = np.nan                  # ~20% missing: fixable
df.loc[rng.random(n) < 0.85, "last_complaint_days"] = np.nan     # ~85% missing: unusable

base = df.copy()

# TRAP 5: 100 exact duplicate rows (customer_id included, so they ARE errors)
df = pd.concat([df, df.sample(100, random_state=1)]).sample(frac=1, random_state=7)
df = df.reset_index(drop=True)
df.to_csv("data/synthetic_churn.csv", index=False)

# --- Overfitting test: only 80 rows plus 30 columns of pure noise ---
tiny = base.sample(80, random_state=3).drop(
    columns=["customer_id", "account_closed", "tenure_years", "contract_code", "last_complaint_days"]
).reset_index(drop=True)
for i in range(30):
    tiny[f"noise_{i}"] = rng.normal(size=80)
tiny.to_csv("data/synthetic_churn_tiny.csv", index=False)

print("rows:", len(df), "| columns:", df.shape[1], "| churn rate:", round(float(base.churn.mean()), 3))
print("exact duplicate rows:", int(df.duplicated().sum()))
print("missing %:", (df.isna().mean() * 100).round(1)[lambda s: s > 0].to_dict())
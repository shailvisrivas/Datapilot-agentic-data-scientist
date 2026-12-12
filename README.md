# DataPilot: an agentic AI data scientist

Upload a CSV, and DataPilot inspects it, proposes a cleaning plan, waits for your approval, trains models, and runs a Critic that checks whether the results can be trusted.

## How it works

```mermaid
flowchart LR
    A["Upload CSV"] --> B["Profiler agent<br/>LLM + profiling tool"]
    B --> C["Cleaning plan<br/>(validated in code)"]
    C --> D{"You review<br/>and approve"}
    D --> E["Clean data"]
    E --> F["Train models<br/>baseline, logistic regression, random forest"]
    F --> G["Critic<br/>leakage, baseline gap, overfitting,<br/>permutation test"]
    G --> H["Report + cleaned CSV"]
```

- **Profiler agent:** the LLM (Gemini) calls a profiling tool and writes an analysis. It only sees summary statistics, never raw rows.
- **Validated plan:** the LLM's plan is returned as structured JSON, and code rejects invented columns and never lets the target be dropped.
- **Human in the loop:** you can edit the columns to drop and the duplicate rule before anything runs.
- **Modeling:** scikit-learn pipelines (imputation, scaling and encoding are fit on training data only) with a baseline, 5-fold cross-validation and a held-out test set.
- **Critic:** single-column leakage check, baseline gap, CV vs test gap, and a permutation test.

## Evaluation on data with a known answer key

I generated a synthetic churn dataset with planted problems (a leaked column, an ID column, redundant columns, a column that is 85% missing, 100 exact duplicates).

| Run | Setup | Baseline | Logistic Reg. | Random Forest | Critic |
|---|---|---|---|---|---|
| A | Duplicates removed, leak dropped | 0.679 | 0.749 | 0.734 | Passed |
| B | Duplicates kept | 0.683 | 0.762 | 0.749 | Passed |
| C | Leak column kept | 0.683 | 1.000 | 1.000 | Flagged leakage (100%) |

Findings:
- The agent caught all planted problems, and also spotted a negative income value I had not planted.
- Keeping duplicates inflated CV scores by about 1 to 1.5 points.
- The permutation test passed even in run C, because leakage beats chance too. That is why the leakage check is separate.

## Limitations and future work
- Classification targets only (up to 10 classes).
- The plan cannot yet act on invalid values such as negative income.
- Imputation happens inside the model pipeline, so the downloaded CSV is cleaned but not imputed.
- No automatic ID-column guard yet.
- LLM output varies between runs (for example, on whether to drop duplicates), so every plan needs approval.
- Accuracy can mislead on imbalanced targets; balanced accuracy and ROC-AUC are planned.

## Run it
```bash
git clone <your-repo-url>
cd datapilot
python -m venv venv
venv\Scripts\activate        # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```
Create a `.env` file with `GEMINI_API_KEY=your_key`, then:
```bash
python get_data.py
python make_synthetic.py
streamlit run app.py
```
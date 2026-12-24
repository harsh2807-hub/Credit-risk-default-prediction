# Case Study 2: Credit Risk Modeling — Loan Default Prediction with Explainability

**Domain:** Consumer Finance / Fintech Risk
**Core techniques:** Multi-table relational feature engineering, imbalanced classification, business-cost threshold optimization, SHAP explainability
**Builds on:** Your Ola attrition experience with imbalanced classification and SMOTE — this project pushes further into relational data engineering and regulatory-grade explainability

---

## 1. Business Problem

A consumer lending institution serves a large population of applicants with thin or no formal credit history — people traditional bureau-score-based lenders would simply reject. The lender needs a model that predicts probability of default well enough to:

1. Avoid approving loans that are very likely to default.
2. Avoid rejecting creditworthy applicants just because they lack a conventional credit trail (this is the lender's actual mission — financial inclusion — so a model that's accurate but indiscriminately conservative defeats the point).
3. **Explain** any individual decision. In most regulatory regimes, an applicant who is rejected is legally entitled to a reason — "the model said so" is not acceptable, so explainability isn't optional polish here, it's a hard requirement.

## 2. Dataset Description & Source

**Dataset:** Home Credit Default Risk
**Source:** Kaggle (hosted by Home Credit Group) — https://www.kaggle.com/c/home-credit-default-risk/data

This is real historical loan application data spread across **seven related tables** joined by client/loan IDs — deliberately left in raw, relational form rather than pre-joined into one clean CSV:

- `application_train.csv` / `application_test.csv` — the main table, one row per loan application, ~307K rows in train, 122 raw columns, binary `TARGET` (1 = defaulted). Roughly 8% of applications in the training set default — a realistic, meaningfully imbalanced rate.
- `bureau.csv` + `bureau_balance.csv` — the applicant's other credit accounts, as reported to a credit bureau.
- `previous_application.csv` — the applicant's prior loan applications with this same lender.
- `POS_CASH_balance.csv` — monthly balance snapshots of prior point-of-sale/cash loans.
- `credit_card_balance.csv` — monthly credit card balance history.
- `installments_payments.csv` — actual repayment history against prior loans (whether payments were on time, late, partial).

`SK_ID_CURR` links every table back to the main application; `SK_ID_BUREAU` and `SK_ID_PREV` link the sub-tables to `bureau` and `previous_application` respectively.

## 3. Project Objectives

1. Build a well-validated, imbalance-aware model predicting probability of default.
2. Engineer meaningful aggregated features from all six auxiliary tables — not just the main application table (this is most of the actual work in this project).
3. Choose an operating decision threshold based on estimated business cost, not a default 0.5 cutoff.
4. Produce both global and per-applicant explanations of the model's decisions using SHAP.

## 4. Step-by-Step Approach

### Step 1 — Understand the Schema Before Writing Code
Sketch the entity relationships (`application` → `bureau` → `bureau_balance`; `application` → `previous_application` → `POS_CASH_balance`/`credit_card_balance`/`installments_payments`) on paper first. Multi-table projects go wrong fastest when you start joining before you understand the keys.

### Step 2 — EDA on the Main Table
- Confirm the target imbalance (~8% default) and decide up front how that will shape your modeling and evaluation choices.
- Map missingness — many columns in `application` are missing more than half their values; you'll need an explicit strategy, not blanket imputation.
- Look for known data quirks before they quietly corrupt a model: `DAYS_EMPLOYED`, for instance, contains a placeholder value (365243) used to represent "not currently employed" — if you don't catch it, it gets treated as a real (and absurd) numeric value.

### Step 3 — Feature Engineering From the Auxiliary Tables
This is the heart of the project. For each auxiliary table, aggregate to exactly one row per `SK_ID_CURR` before joining back to the main table:
- From `bureau`: number of previous credits, count of active vs. closed accounts, average/max overdue amount, an approximate credit-utilization ratio.
- From `installments_payments`: proportion of installments paid late, average days late, ratio of amount paid to amount due.
- From `credit_card_balance`: average utilization, number of months over the credit limit.
- Use standard aggregation functions (count, mean, max, min, std) per group, and name features so their source table is traceable — you'll want a feature dictionary later.

### Step 4 — Handle Imbalance and Missingness Deliberately
- You already know SMOTE from the Ola project — here, explicitly compare it against `class_weight='balanced'` and against doing nothing but tuning the decision threshold. Report which approach wins on the validation set and why, rather than defaulting to the technique you already know.
- For high-missingness columns, make an explicit, documented decision per case: impute, flag as a "missing" category, or drop — don't apply one blanket rule to 122+ columns.

### Step 5 — Modeling
- Train a **logistic regression** baseline — interpretable, and a realistic stand-in for what a regulated lender might actually deploy.
- Train a **gradient boosting model** (LightGBM or XGBoost) as your higher-performance candidate.
- Use stratified k-fold cross-validation throughout, given the imbalance.

### Step 6 — Business-Cost Threshold Optimization
Define an approximate cost matrix — e.g., the cost of approving a loan that defaults vs. the cost (lost interest, mission cost) of rejecting an applicant who would have repaid. Choose your operating threshold to minimize expected cost under that matrix, and show how that threshold compares to what you'd get by just maximizing F1 or using 0.5.

### Step 7 — Explainability
- Global SHAP summary plot — which features drive risk across the whole population?
- Local SHAP explanations for a handful of individual applicants, as if you were producing the "reason for this decision" a real applicant could be shown.
- Compare what the logistic regression coefficients say against what SHAP says for the boosted model — do they broadly agree?

### Step 8 — Reporting
Write a short model card: performance, key limitations, and a note on fairness — e.g., does the model implicitly penalize applicants with thin bureau history, which may just mean "newly banked" rather than "risky"? You won't have protected-attribute data to test this directly, but flagging it as a monitoring concern is itself good practice.

## 5. Expected Deliverables

- A notebook (or small notebook set — one for feature engineering per table, one for modeling) that runs end to end.
- A feature dictionary documenting every engineered feature, its source table, and what it means in plain English.
- A one-page model card (performance, limitations, fairness notes).
- SHAP visualizations: one global summary, a few individual explanations.
- A GitHub repo with a README that explains your table-join strategy — this is the part a reviewer will look at first.

## 6. Evaluation Metrics

- **AUC-ROC** — the competition's own primary metric, so your results are comparable against a well-documented public benchmark.
- **Precision-Recall AUC** — more informative than ROC-AUC alone given the ~8% imbalance.
- **KS-statistic** — a standard credit-scoring metric measuring separation between the good and bad populations.
- **Calibration curve** (predicted probability vs. actual default rate by bin) — critical here because in credit risk, the probability itself is often used downstream (e.g., for pricing), not just the rank order.
- **Business-cost-weighted confusion matrix** at your chosen threshold from Step 6.

## 7. Possible Challenges & How to Handle Them

- **Seven-table joins at scale.** Aggregate each auxiliary table down to one row per applicant *before* joining, use appropriately compact dtypes, and avoid materializing a giant flat join until you actually need it.
- **The `DAYS_EMPLOYED` anomaly** (and others like it). Always profile min/max/value-counts on every numeric column before modeling — this single column has tripped up a lot of first-time analysts on this exact dataset.
- **Leakage from auxiliary tables.** Some records in `previous_application`/`POS_CASH_balance`/etc. could, in edge cases, reflect information effectively unavailable at the original decision point — be deliberate about what you include.
- **High-missingness columns.** Resist the urge to `dropna()` your way out — document a real per-column decision.
- **Interpretability vs. performance tradeoff.** Be ready to justify, in the model card, why you're recommending the boosted model + SHAP over the plain logistic regression, tying it back to the business-cost framing from Step 6.

## 8. What Makes This Better Than an Average Tutorial Project

Almost every beginner classification project — including a churn project built on one clean CSV — skips the hardest and most realistic part of real risk modeling: **relational feature engineering across multiple linked tables**, which is exactly how loan, transaction, and behavioral data actually lives in production systems. On top of that, this project requires a **business-cost-based decision threshold** instead of a default 0.5 cutoff, and **individual-level SHAP explanations** tied to a genuine regulatory requirement (explainable credit decisions) rather than a generic feature-importance bar chart. Doing all three — multi-table engineering, cost-aware thresholding, and real explainability — is what separates a credit-risk *case study* from a credit-risk *tutorial*.

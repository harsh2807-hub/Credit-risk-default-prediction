# Credit risk modelling: predicting loan default (Home Credit)

A bank has to decide who gets a loan. This project builds a model that gives each applicant a **probability of default** and turns it into an approve or reject decision using the **money cost of each mistake**. The data is the Kaggle competition [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk): seven tables, 307,511 applicants, 8.07% of whom defaulted.

## Results

| model | ROC-AUC | PR-AUC | KS |
|---|---|---|---|
| logistic regression, cross-validated | 0.7618 | 0.2442 | 0.3931 |
| logistic regression, holdout | 0.7663 | 0.2572 | 0.4012 |
| LightGBM, cross-validated | 0.7729 | 0.2613 | 0.4102 |
| LightGBM, holdout | 0.7755 | 0.2758 | 0.4161 |

- **Decision cutoff:** I assume a missed defaulter costs 5 units and a rejected good customer costs 1 unit (my assumption, not Home Credit's figure). The cheapest cutoff on the training predictions is 0.16.
- **On the holdout** (61,503 applicants, used once), this cutoff flags 12.8% of applicants and costs 20,000 units, against 24,825 for approving everyone: a saving of **19.4%**.
- **Calibration:** the predicted probabilities match reality (average prediction 0.0801, actual default rate 0.0807).
- **What drives the score:** the three external scores (`EXT_SOURCE_1`, `_2`, `_3`) come first. The 32 features I built from the side tables carry 26.6% of the total SHAP importance, and six of them are in the top 20.

Full details: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) and [`docs/FEATURE_DICTIONARY.md`](docs/FEATURE_DICTIONARY.md).

## How the seven tables are joined

The main table `application_train` has one row per applicant (key `SK_ID_CURR`). The six other tables have many rows per applicant, so joining them directly multiplies the rows: a raw join of `bureau` turned 307,511 applicants into 1,509,345 rows. I therefore summarise every side table to **one row per applicant first** and only then join it to the main table with a **left join**, which keeps all 307,511 applicants. After the joins I checked that the table still has 307,511 rows and that no `SK_ID_CURR` appears twice.

| side table | how it links to the applicant | features per applicant |
|---|---|---|
| `bureau` | `SK_ID_CURR` | 11 (number of credits, active, overdue, debt ratio, ...) |
| `bureau_balance` | only by loan (`SK_ID_BUREAU`): summarised per loan, then attached to the applicant through `bureau`; 43,041 loans with no owner in `bureau` are dropped | 5 (months, late months, worst status) |
| `previous_application` | `SK_ID_CURR` | 6 (applications, refusals, average approved credit) |
| `installments_payments` | `SK_ID_CURR` | 4 (share late, share underpaid, ...) |
| `POS_CASH_balance` | `SK_ID_CURR` | 3 |
| `credit_card_balance` | `SK_ID_CURR` | 3 (average utilisation, ...) |

Rules I followed:
1. **Shares are computed after summing** (late payments divided by all payments), not as an average of averages.
2. **Empty is not 0.** An applicant with no history in a table gets empty values, which is different from "history but nothing wrong". Each table also has a flag (`no_bureau`, `no_card`, ...), so the model can use the fact that the history is missing.
3. **No feature uses the target.** The summaries use only the side tables. Anything learned from data (medians, categories, scaling) comes from the training rows only, after the split.
4. **Nothing is dropped for being empty.** Each group of empty values has its own decision (notebook 06, section 6.7).
5. **No record is dated after the application.** In every side table the dates are relative to the application day, and the latest values are -1 day or month (`installments_payments`, `POS_CASH_balance`, `credit_card_balance`, `previous_application`) or 0 (`bureau`, `bureau_balance`).

The result is 32 engineered features and 8 flags on top of the 120 original columns.

## Key decisions

- **Imbalance:** only 8.07% default, so accuracy is useless. I judge models with ROC-AUC, PR-AUC and KS, and choose the cutoff by cost. I did not use SMOTE or class weights, because they pushed the average predicted probability from 0.08 to about 0.4 and the cost rule needs real probabilities.
- **Test plan:** a stratified 80/20 split (246,008 training and 61,503 holdout rows, `random_state=42`). Cross-validation (5 folds) runs on the training rows only. The holdout is opened once.
- **Placeholder in `DAYS_EMPLOYED`:** 55,374 applicants (18.01%, mostly pensioners) have the value 365,243. I replaced it with an empty value and added the flag `employment_not_applicable`, because this group defaults less (5.40% against 8.66%).
- **Missing values:** one decision per group of columns (trees keep the gaps, the logistic regression uses medians plus flags).
- **Why LightGBM with SHAP:** it is better than the logistic regression on every metric and costs 359 units (1.8%) less on the holdout, and SHAP gives back the explanations (global ranking, direction and the exact reasons for one applicant).

## Fairness notes

- Applicants with **no bureau history** default more often (10.14% against 7.73%) and the model predicts that correctly, but they are flagged more often (17.92% against 11.92%).
- **Gender and age** are used by the model (gender is the 8th most important feature). Men are flagged more often than women (18.17% against 9.99%) and applicants under 30 more often than those over 45 (23.23% against 7.47%). In each group the predicted rate is close to the actual rate. Removing gender lowers the AUC by only 0.0014.

## Limitations

- The 5 to 1 cost ratio is an assumption. The best cutoff moves from 0.24 (ratio 3) to 0.05 (ratio 20).
- Rejected applicants are not in the data, and the data has no calendar dates, so I could not test for drift over time.
- Most applicants have no credit card (71.7%) or no monthly bureau history (70.0%), so those features are empty for them.
- 2,905 instalments without a payment date were counted as late and underpaid.
- The holdout is one sample of 61,503 applicants, so its scores have some noise.

## The notebooks

| notebook | what it does |
|---|---|
| `01_schema_and_eda` | how the tables connect, the main table, missing and strange values, the test plan |
| `02_features_bureau` | 11 features from `bureau` |
| `03_features_bureau_balance` | 5 features from `bureau_balance` |
| `04_features_previous_application` | 6 features from `previous_application` |
| `05_features_monthly_tables` | 10 features from instalments, POS and credit cards |
| `06_join_clean_split_imbalance` | the join, cleaning, the split, missing-value decisions, imbalance |
| `07_modelling` | cross-validation of both models, holdout, calibration |
| `08_business_cost_threshold` | the cost cutoff and its sensitivity |
| `09_shap_explanations` | global and single-applicant explanations, comparison with the logistic regression |
| `10_model_card_and_fairness` | results table, fairness checks, limitations, feature dictionary, model card |

## How to run

1. Download the Kaggle data and put the CSV files in `data/raw/` (the data is not in this repo, it is about 2.5 GB).
2. Create an environment with Python 3.11 and run `pip install -r requirements.txt`.
3. Run the notebooks in order, from inside the `notebooks/` folder (they find the project folder from there). Notebooks 02 to 06 write their results to `data/processed/`, and 07 saves the model in `models/`.
4. Memory: I ran everything on a laptop with 6 GB of RAM. The big tables are read with only the needed columns, and the model data is stored as `float32`.

## Folders

```
data/raw/        Kaggle CSV files (not in the repo)
data/processed/  feature files and predictions written by the notebooks (not in the repo)
notebooks/       the ten notebooks
models/          the saved LightGBM model (lgbm.txt)
outputs/figures/ all plots
docs/            feature dictionary and model card
```

# Model card: credit default risk (Home Credit)

## Purpose and intended use
The model estimates the probability that a loan applicant will not repay. It is meant to help a credit officer decide who to send to manual review or reject, and not to make decisions on its own.

## Data
Home Credit Default Risk (Kaggle): 307,511 applicants, 8.07% of them defaulted. The model uses 160 columns: 120 original application columns, 32 features I built from six side tables (credit bureau, earlier applications, instalments, POS loans and credit cards) and 8 missing-value flags (docs/FEATURE_DICTIONARY.md). The data was split 80/20 into 246,008 training and 61,503 holdout applicants, and the holdout was used once.

## Models
Main model: LightGBM (400 trees, learning rate 0.05, 31 leaves), explained with SHAP. Benchmark: a logistic regression on scaled features. I did not use SMOTE or class weights, because they pushed the average predicted probability from 0.08 to about 0.4 and the probabilities are needed for the cost rule.

## Performance
| model | ROC-AUC | PR-AUC | KS |
|---|---|---|---|
| logistic regression, cross-validated | 0.7618 | 0.2442 | 0.3931 |
| logistic regression, holdout | 0.7663 | 0.2572 | 0.4012 |
| LightGBM, cross-validated | 0.7729 | 0.2613 | 0.4102 |
| LightGBM, holdout | 0.7755 | 0.2758 | 0.4161 |

## Calibration
The predicted probabilities match reality: the average prediction is 0.0801 against an actual default rate of 0.0807, and the Brier score is 0.0663 (0.0742 for always predicting the average).

## Decision cutoff and cost assumption
I assume a missed defaulter costs 5 units and a rejected good customer costs 1 unit (my assumption, not Home Credit's figure). The cheapest cutoff is 0.16: on the holdout it flags 7,859 applicants (12.8%) and costs 20,000 units, against 24,825 for approving everyone, a saving of 19.4%. With a ratio of 3, 10 or 20 the best cutoff would be 0.24, 0.09 or 0.05, so the business must confirm the ratio.

## What drives the score
The three external scores (EXT_SOURCE_2, 3 and 1) matter most. A low external score, a high credit card utilisation and a high share of late instalments raise the predicted risk. The 32 features I built carry 26.6% of the total importance, and six are in the top 20.

## Fairness notes
Applicants with no bureau history default more often (10.14% against 7.73%) and the model predicts that correctly, but they are flagged more often (17.92% against 11.92%). Men are flagged more often than women (18.17% against 9.99%) and applicants under 30 more often than those over 45 (23.23% against 7.47%), and in each group the predicted rate is close to the actual rate. Gender is the 8th most important feature. Removing it lowers the AUC by only 0.0014, so I would remove it in production after checking with compliance.

## Limitations
The 5 to 1 cost ratio is an assumption. Rejected applicants are not in the data, and the data has no dates, so I could not test drift over time. Most applicants have no card (71.7%) or no monthly bureau history (70.0%), so those features are empty for them. 2,905 instalments without a payment date were counted as late and underpaid. The holdout is one sample of 61,503 applicants, so its scores have some noise.

## Monitoring
After launch, compare each month: the share of applicants flagged (expected about 12.8%), the average predicted probability against the actual default rate of matured loans, the AUC on new loans, the share of empty external scores, and the flag rates by gender, age and bureau history.

# Feature dictionary

The model uses 160 columns: 120 original columns from the Home Credit application table, 32 features built from the six side tables (listed below, one table per source) and 8 flags that mark missing information. The 120 original columns are described in the Kaggle file `HomeCredit_columns_description.csv` (it has 122 columns, including `SK_ID_CURR` and `TARGET`, which are not inputs to the model).

Every engineered feature has one row per applicant (`SK_ID_CURR`). An empty value means the applicant has no history in that table, which is different from 0.

## bureau (11 features)

Each feature has one row per applicant (`SK_ID_CURR`). "No history" means the applicant has no row in `bureau` (44,020 applicants, 14.31%), and every feature is empty for them.

| feature | meaning | how computed | missing rule |
|---|---|---|---|
| `bureau_n_credits` | number of credits at other lenders | count of the applicant's `bureau` rows | empty if no history |
| `bureau_n_active` | how many of those credits are still active | sum of a 0/1 flag for `CREDIT_ACTIVE == "Active"` | empty if no history |
| `bureau_share_active` | share of credits still active (0 to 1) | `bureau_n_active / bureau_n_credits` | empty if no history |
| `bureau_n_overdue` | number of credits currently overdue | sum of a 0/1 flag for `CREDIT_DAY_OVERDUE > 0` | empty if no history; 0 if history but none overdue |
| `bureau_max_days_overdue` | worst delay, in days | max of `CREDIT_DAY_OVERDUE` | empty if no history; 0 if none overdue |
| `bureau_debt_sum` | total amount still owed | sum of `AMT_CREDIT_SUM_DEBT` with `min_count=1` | empty if no history, or if every debt is unknown (never a false 0); can be negative (overpayment) |
| `bureau_credit_sum` | total credit granted | sum of `AMT_CREDIT_SUM` with `min_count=1` | empty if no history, or if every amount is unknown |
| `bureau_debt_ratio` | share of granted credit still owed | `bureau_debt_sum / bureau_credit_sum` | empty if no history, if the debt is unknown, or if the credit sum is 0 (never infinity); can be above 1 |
| `bureau_last_credit_days` | when the newest credit was taken (days before the application, negative) | max of `DAYS_CREDIT` | empty if no history |
| `bureau_first_credit_days` | when the oldest credit was taken (days before the application, negative) | min of `DAYS_CREDIT` | empty if no history |
| `bureau_n_types` | number of distinct credit types used (at most 6 seen) | number of distinct `CREDIT_TYPE` values | empty if no history |

## bureau_balance (5 features)

Each feature has one row per applicant (`SK_ID_CURR`). A "late month" is a month with `STATUS` 1 to 5; `C` (closed) and `X` (unknown) are not late. "No monthly history" means none of the applicant's bureau loans has records in `bureau_balance`, which is 70% of applicants (215,280), and every feature is empty for them. The 43,041 loans in `bureau_balance` that have no owner in `bureau` are dropped.

| feature | meaning | how computed | missing rule |
|---|---|---|---|
| `bb_n_loans` | number of the applicant's loans that have monthly records | count of loans per applicant | empty if no monthly history |
| `bb_n_months` | total months of records across those loans | sum of months per loan | empty if no monthly history |
| `bb_n_late_months` | number of months that were late | sum of late months per loan | empty if no monthly history; 0 if there is history but no late month |
| `bb_share_late` | share of the months that were late (0 to 1) | `bb_n_late_months / bb_n_months`, divided after summing | empty if no monthly history |
| `bb_worst_status` | worst status seen in any month (0 to 5) | max of the per-loan worst status, with C and X counted as 0 | empty if no monthly history; 0 means no recorded delay, or only closed or unknown months |

## previous_application (6 features)

Each feature has one row per applicant (`SK_ID_CURR`). "No earlier application" means the applicant has no row in `previous_application` (16,454 of the 307,511 training applicants, 5.35%), and every feature is empty for them. Only the status `Refused` counts as a refusal; `Canceled` and `Unused offer` do not.

| feature | meaning | how computed | missing rule |
|---|---|---|---|
| `prev_n_apps` | number of earlier applications at Home Credit | count of the applicant's rows | empty if no earlier application |
| `prev_n_approved` | how many of them were approved | sum of a 0/1 flag for status `Approved` | empty if no earlier application; 0 if none approved |
| `prev_n_refused` | how many of them were refused | sum of a 0/1 flag for status `Refused` | empty if no earlier application; 0 if none refused |
| `prev_share_refused` | share of earlier applications that were refused (0 to 1) | `prev_n_refused / prev_n_apps`, divided after summing | empty if no earlier application |
| `prev_approved_credit_mean` | average credit of the approved applications | mean of `AMT_CREDIT` over approved applications only | empty if no earlier application, or if none was approved (1,159 applicants) |
| `prev_last_decision_days` | when the most recent earlier decision was made, in days before this application (negative; -304 means about 10 months before) | max of `DAYS_DECISION` | empty if no earlier application |

## installments_payments (4 features)

| feature | meaning | how computed | missing rule |
|---|---|---|---|
| `inst_n_payments` | number of instalment payments in the applicant's history | count of the applicant's rows in `installments_payments` | empty if no instalment record (15,868 applicants) |
| `inst_share_late` | share of instalments paid late (0 to 1) | late payments / payments, divided after summing; late = paid after the due date, or no payment date recorded (assumed missed) | empty if no instalment record |
| `inst_max_days_late` | longest delay on any instalment, in days (negative means always early) | max of `DAYS_ENTRY_PAYMENT` − `DAYS_INSTALMENT` | empty if no instalment record, or if none of their payments has a payment date |
| `inst_share_underpaid` | share of instalments paid below the amount due (0 to 1) | underpaid payments / payments; underpaid = `AMT_PAYMENT` below `AMT_INSTALMENT`, or no payment recorded | empty if no instalment record |

## POS_CASH_balance (3 features)

| feature | meaning | how computed | missing rule |
|---|---|---|---|
| `pos_n_months` | number of monthly POS/cash loan records | count of the applicant's rows in `POS_CASH_balance` | empty if no POS record (18,067 applicants) |
| `pos_share_dpd_months` | share of POS months with days past due above 0 (0 to 1) | months with `SK_DPD` above 0 / months | empty if no POS record |
| `pos_max_dpd` | worst month of days past due | max of `SK_DPD` | empty if no POS record |

## credit_card_balance (3 features)

| feature | meaning | how computed | missing rule |
|---|---|---|---|
| `cc_n_months` | number of monthly credit card records | count of the applicant's rows in `credit_card_balance` | empty if no card (220,606 applicants, 71.74%) |
| `cc_mean_utilisation` | average share of the card limit used (can be above 1) | mean of `AMT_BALANCE` / `AMT_CREDIT_LIMIT_ACTUAL` over months with a limit above 0 | empty if no card, or if the limit was always 0 (1,113 applicants) |
| `cc_share_dpd_months` | share of card months with days past due above 0 (0 to 1) | months with `SK_DPD` above 0 / months | empty if no card |

## Flags (8)

| feature | meaning | how computed | missing rule |
|---|---|---|---|
| `employment_not_applicable` | the employment date was the placeholder 365,243 (55,374 applicants, 18.01%, mostly pensioners) | 1 if `DAYS_EMPLOYED == 365243`, set before the placeholder was replaced by an empty value | never empty |
| `no_bureau` | no credit bureau history | 1 if `bureau_n_credits` is empty (14.3% of applicants) | never empty |
| `no_bureau_monthly` | no monthly bureau records | 1 if `bb_n_loans` is empty (about 70%) | never empty |
| `no_prev_app` | no earlier application at Home Credit | 1 if `prev_n_apps` is empty (5.4%) | never empty |
| `no_instalments` | no instalment history | 1 if `inst_n_payments` is empty (5.2%) | never empty |
| `no_pos` | no POS or cash loan records | 1 if `pos_n_months` is empty (5.9%) | never empty |
| `no_card` | no credit card records | 1 if `cc_n_months` is empty (71.7%) | never empty |
| `building_data_missing` | the building columns are empty (they go missing together) | 1 if `TOTALAREA_MODE` is empty (48.3%) | never empty |

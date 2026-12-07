# TPRetentionCopilot
# TataPlay Subscriber Analytics — Part A: Data Foundation

This repository contains the data auditing, cleaning, validation, and SQLite storage pipeline for the TataPlay subscriber and recharge datasets. Every downstream module (Parts B, C, and D) reads exclusively from `data/clean/*.csv` and `data/tataplay.db`.

---

## 1. Environment & Repository Setup

1. Created an isolated virtual environment (`.venv`), installed required dependencies (`pandas`, `numpy`), and froze exact versions into `requirements.txt`.
2. Configured `.gitignore` to exclude `.env`, `.venv/`, `__pycache__/`, and local cache artifacts.
3. Executed `python generate_data.py` to produce the raw inputs and committed the two supplied scripts unmodified.

---

## 2. Raw Data Audit (`subscribers.csv` & `recharges.csv`)

### `subscribers.csv`
* **Shape:** `2,415` rows $\times$ `11` columns
* **Duplicates & Keys:** `15` exact duplicate rows; `2,400` distinct `subscriber_id` values
* **Data Quality Findings:**
  * `99` blank `age` values
  * `6` `age` values outside the valid `[10, 100]` range
  * `116` blank `payment_mode` values (`114` remaining after duplicate removal)
  * `22` distinct raw spellings in `city`
  * `6` distinct raw spellings in `auto_renew`
  * `516` blank `next_cycle_recharge_inr` values

### `recharges.csv`
* **Shape:** `13,055` rows $\times$ `6` columns
* **Duplicates & Keys:** `60` exact duplicate rows; `12,995` distinct `recharge_id` values
* **Data Quality Findings:**
  * `366` `amount_inr` entries containing non-numeric text (e.g., `"INR 498"`) prior to deduplication (`364` after removing exact duplicates and orphan records)
  * `6` distinct raw spellings in `status`
  * `10` rows referencing a `subscriber_id` that does not exist in `subscribers.csv`

---

## 3. Cleaning Rules & Modification Counts

### Policy on Missing Values (Data Leakage Prevention)
**No missing values were imputed or filled in Part A.** After cleaning, `104` missing `age` values, `114` missing `payment_mode` values, and missing `next_cycle_recharge_inr` values remain untouched in `data/clean/subscribers.csv`. Imputation belongs strictly inside the Part B modeling pipeline *after* the train/test split so that summary statistics computed from test rows cannot leak into training transformations.

### `subscribers.csv` Cleaning Log (`2,415` $\rightarrow$ `2,400` rows)
| Step | Rule Applied | Rows / Values Affected | Post-Clean Verification |
| :--- | :--- | :--- | :--- |
| 1. Deduplication | Dropped exact duplicate rows (`drop_duplicates()`). | **15** duplicate rows removed | `2,400` unique subscribers remain |
| 2. City Standardization | Trimmed whitespace, lowercased, and mapped aliases (`Bangalore` $\rightarrow$ `Bengaluru`, `Bombay` $\rightarrow$ `Mumbai`, `Madras` $\rightarrow$ `Chennai`, `Calcutta` $\rightarrow$ `Kolkata`, `New Delhi` $\rightarrow$ `Delhi`, `Hyd` $\rightarrow$ `Hyderabad`). | Standardized **22** raw variants into **7** canonical cities | Mumbai: `524`, Delhi: `436`, Chennai: `391`, Bengaluru: `386`, Hyderabad: `262`, Pune: `245`, Kolkata: `156` |
| 3. Auto-Renew Normalization | Trimmed whitespace, lowercased, and mapped boolean/text flags to `Yes` / `No`. | Standardized **6** raw variants into **2** canonical values | `No`: `1,355` \| `Yes`: `1,045` |
| 4. Age Range Validation | Coerced `age` to numeric and replaced values `< 10` or `> 100` with `NaN`. | **6** out-of-range values converted to `NaN` | `104` total missing `age` values (`99` original blanks + `6` invalid - `1` duplicate blank) |
| 5. Churn & Payment Integrity | Verified target indicator and missingness after deduplication. | `2` duplicate rows with blank `payment_mode` removed | `114` missing `payment_mode`; `514` churned subscribers (`21.42%`) |

### `recharges.csv` Cleaning Log (`13,055` $\rightarrow$ `12,985` rows)
| Step | Rule Applied | Rows / Values Affected | Post-Clean Verification |
| :--- | :--- | :--- | :--- |
| 1. Deduplication | Dropped exact duplicate rows (`drop_duplicates()`). | **60** duplicate rows removed | `12,995` rows remain |
| 2. Referential Integrity | Filtered out rows whose `subscriber_id` is absent from cleaned `subscribers.csv`. | **10** orphan rows removed | `12,985` valid recharge rows remain |
| 3. Status Normalization | Trimmed whitespace and lowercased `status`. | Standardized **6** raw variants into **3** lowercase states | `success`: `11,442`, `failed`: `1,422`, `pending`: `121` |
| 4. Amount Reconstruction | Coerced `amount_inr` to float; replaced non-numeric strings (e.g., `"INR 498"`) with that subscriber's `monthly_recharge_inr`. | **364** non-numeric amounts rebuilt | Total successful recharge revenue: **INR 6,457,573** |
| 5. Date Parsing | Parsed `recharge_date` with `pd.to_datetime()` and formatted as ISO `YYYY-MM-DD`. | **12,985** dates standardized | Clean date type stored in CSV and SQLite |

### `plans.csv`
* Copied unmodified from raw input to `data/clean/plans.csv` and loaded into SQLite table `plans`.

---

## 4. SQLite Storage & Query Results (`sql/queries.sql`)

All three clean tables are stored in `data/tataplay.db` (`subscribers`, `recharges`, `plans`). Unless otherwise stated, queries filter on `status = 'success'`.

### Q1 — Revenue by Plan
*Confirmed via `pandas` `groupby("plan_name")` cross-check (e.g., `Premium`: sum = `1,471,199.00`, mean = `860.35`, nunique = `339`).*

| `plan_name` | `total_revenue_inr` | `avg_recharge_inr` | `distinct_subscribers` |
| :--- | ---: | ---: | ---: |
| Premium | 1,471,199.00 | 860.35 | 339 |
| Standard | 1,323,622.00 | 492.60 | 559 |
| Standard HD | 1,283,471.00 | 645.61 | 407 |
| Premium Plus | 1,262,398.00 | 1,075.30 | 228 |
| Basic | 782,554.00 | 326.61 | 493 |
| Basic Lite | 334,329.00 | 224.83 | 298 |

### Q2 — Subscribers Who Never Successfully Recharged
* **Result Summary:** **76** subscribers have zero successful recharges, of whom **68** have `tenure_months = 0`.
* **Why `INNER JOIN` would silently hide these 76 subscribers:** An `INNER JOIN` retains only rows where a `subscriber_id` matches in both `subscribers` and the successful `recharges` subset, discarding any subscriber who has no matching recharge row. A `LEFT JOIN` preserves all 2,400 rows from `subscribers` and populates unmatched recharge attributes with `NULL`, allowing `WHERE r.recharge_id IS NULL` to isolate those 76 accounts.

### Q3 — Spender Ranking Within a City (`RANK` vs. `DENSE_RANK` vs. `ROW_NUMBER`)

#### Count of Subscribers with `RANK() = 1` vs. `ROW_NUMBER() = 1` per City
| `city` | Subscribers with `RANK() = 1` | Subscribers with `ROW_NUMBER() = 1` |
| :--- | ---: | ---: |
| Bengaluru | 10 | 1 |
| Chennai | 10 | 1 |
| Delhi | 5 | 1 |
| Hyderabad | 5 | 1 |
| Kolkata | 2 | 1 |
| Mumbai | 6 | 1 |
| Pune | 4 | 1 |

#### First Four Rows for Kolkata
| `city` | `subscriber_id` | `total_spend` | `RANK()` | `DENSE_RANK()` | `ROW_NUMBER()` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Kolkata | TP00074 | 6,876.00 | 1 | 1 | 1 |
| Kolkata | TP00917 | 6,876.00 | 1 | 1 | 2 |
| Kolkata | TP00143 | 6,582.00 | 3 | 2 | 3 |
| Kolkata | TP01355 | 6,582.00 | 3 | 2 | 4 |

* **Function Selection for "Top Spender per City":** Use `RANK()` (filtering `WHERE rnk = 1`) because it returns all tied co-leaders at the top spend level (such as both `TP00074` and `TP00917` in Kolkata at INR 6,876), whereas `ROW_NUMBER()` arbitrarily omits tied co-leaders based on the tie-breaker and `DENSE_RANK()` differs from `RANK()` only at rank 2+ following a tie rather than at rank 1.

### Q4 — Running Total of Successful Recharges (`TP00010`)
* **Result Summary:** **5** successful recharge rows for `TP00010`, ending at a cumulative running total of **INR 2,490**.

| Row | `subscriber_id` | `status` | `running_total_inr` |
| :---: | :--- | :--- | ---: |
| 1 | TP00010 | success | 498.00 |
| 2 | TP00010 | success | 996.00 |
| 3 | TP00010 | success | 1,494.00 |
| 4 | TP00010 | success | 1,992.00 |
| 5 | TP00010 | success | 2,490.00 |

---

## 5. Acceptance Criteria Checklist
- [x] Raw audit figures match exact reference counts.
- [x] Cleaned counts and category distributions match exact reference counts.
- [x] `data/clean/subscribers.csv`, `data/clean/recharges.csv`, `data/clean/plans.csv`, and `data/tataplay.db` exist.
- [x] Zero missing values were filled in Part A, documented with rationale.
- [x] `sql/queries.sql` contains Q1–Q4 and produces exact reference outputs.
----------------------------------------------------------------
Task 1: Problem Framing & Class BalanceFraming QuestionAnswerWhat decision does the prediction drive?Whether to proactively send a retention offer (discount/bonus) to a subscriber before the April 2026 billing cycle.Who acts and what do they do differently?The Retention Desk prioritizes high-risk subscribers flagged by the model for targeted outreach and retention incentives instead of taking no action or discounting the entire subscriber base.Exact target columnchurned (binary indicator from subscribers.csv showing whether the subscriber cancelled in April 2026).Target typeCategory (binary classification: 1 = churns in April 2026, 0 = stays).Cost of a wrong predictionFalse Negative (missed churner): INR 1,200 in lost subscription revenue.False Positive (unnecessary offer to a loyal subscriber): INR 300 in wasted retention incentive cost.Class Balance: 514 churners out of 2,400 subscribers (21.42%), and 1,886 non-churners (78.58%).Task 2: Split Strategy & Data Leakage AnalysisThree-Way Split Purpose & Test Set Rule:Training set (1,440 rows; 308 churners): Used exclusively to fit imputers, scalers, encoders, model weights, and cross-validation hyperparameter searches.Validation set (480 rows; 103 churners): Used to compare candidate model families, inspect overfitting, and select the cost-optimal classification threshold.Test set (480 rows; 103 churners): Used once and only at the very end (Task 6) to obtain an unbiased estimate of real-world deployment cost and performance after all modeling and threshold decisions are frozen.Leakage Columns Identified: closure_request_logged and next_cycle_recharge_inr.Why the Leaky Model Cannot Ship: Both closure_request_logged and next_cycle_recharge_inr record events that happen after or as the April 2026 churn outcome is realized, so neither value exists at prediction time on March 31, 2026. Shipping a model that relies on post-outcome signals produces artificially inflated offline scores (~0.983 accuracy, ~0.961 F1) but fails in production when those fields are unavailable or unpopulated for active subscribers.Task 3: Preprocessing Without LeakageWhy Training Mean Differs from Full-Data Mean: Fitting StandardScaler on the 1,440 training rows yields a mean tenure_months of 22.65 versus 22.46 across all 2,400 rows because the random sample in the training partition has a slightly higher average tenure than the held-out validation and test splits; computing statistics strictly on training rows prevents distributional information from the validation and test sets from leaking into feature scaling.Task 4: Overfitting & Depth Sweep AnalysisWhy the Generalization Gap Widens: As max_depth increases from 1 to 10, training accuracy climbs steadily from ~0.815 to ~0.957 while validation F1 peaks around depth 6 (~0.545) and then drops to ~0.44 at depth 10—demonstrating classic variance-driven overfitting. Because a greedy decision tree recursively splits on whichever local feature reduces node impurity most without global lookahead, deep branches isolate tiny, noisy pockets of training subscribers that do not generalize to unseen validation rows.Task 5: Cross-Validation ConsistencyGrid Search Scope: Logistic Regression evaluates 5 combinations (25 fits across 5 folds); Random Forest evaluates $3 \times 5 \times 3 =$ 45 combinations (225 fits across 5 folds).Model Consistency: Logistic Regression is substantially more consistent across folds (CV F1 std ~0.035 vs. Random Forest's ~0.060), which matters in production because lower fold-to-fold variance means the model's churn probabilities and downstream cost estimates remain stable when deployed to new monthly subscriber cohorts rather than swinging sharply with minor sample fluctuations.Task 6: Model Selection JustificationSelected Model: Random Forest (at its validation-optimal threshold of 0.30), which achieves the lowest validation cost (INR 51,900 vs. Logistic Regression's INR 56,400).Trade-Off Justification: Random Forest is chosen because its non-linear interactions capture compound churn drivers—such as high support calls combined with lapsing recharge recency—lowering expected retention spend by INR 4,500 on the validation set while keeping total cost well below 60% of the no-action baseline. Although Logistic Regression offers straightforward additive log-odds weights, Random Forest still provides clear global feature importances (feature_importances_) and individual decision-path explanations for the retention desk, making the cost savings worth the modest reduction in linear transparency.Task 7: Feature Drivers & Data Governance StatementBusiness Interpretation of Key Features:support_calls_90d (Top RF importance ~0.20; LR sign + ~ +1.07): Frequent recent support contacts signal unresolved service friction, making the subscriber substantially more likely to cancel.recency_days (RF importance ~0.09): Longer gaps since the last successful recharge indicate disengagement or payment lapse ahead of cancellation.tenure_months (RF importance ~0.08; LR sign - ~ -0.51): Longer-tenured subscribers exhibit stronger habit and loyalty, reducing churn risk.n_failed_6m (LR sign + ~ +0.21): Repeated failed recharge attempts point to billing friction or involuntary payment drop-off that precedes churn.Leakage-Free Governance & Evaluation Order:Explicit Guarantee: No imputer, scaler, one-hot encoder, hyperparameter search, or threshold search ever saw any test-set rows.Strict Execution Order:Train / Validation / Test Split (train_test_split): Held out 20% test set (480 rows) first, then split remaining 80% into train (1,440 rows) and validation (480 rows).Training Set (1,440 rows): Fitted ColumnTransformer (median/mode imputers, standard scaler, one-hot encoder), ran 5-fold GridSearchCV, and fitted final candidate pipelines.Validation Set (480 rows): Evaluated baselines, depth sweeps, tuned models, ran the 0.10–0.90 cost-based threshold sweep, and selected the winning model + threshold.Test Set (480 rows): Scored once at the very end using the frozen pipeline and validation-chosen threshold to report final metrics and export outputs/test_scores.csv.
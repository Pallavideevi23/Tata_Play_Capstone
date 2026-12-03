# Tata_Play_Capstone

**Tata Play Subscriber Retention & Support Copilot**

## Overview

This repository builds a reproducible, end-to-end capstone using synthetic subscriber data. It audits and cleans the data, stores it in SQLite, predicts April 2026 churn, groups subscribers into behavior segments, estimates next-cycle recharge value, and uses an offline language-model mock for ticket and policy workflows. All money amounts are in INR. The supplied `generate_data.py` and `mock_llm.py` are included unchanged.

## Reproduce

Use Python 3.12. The embedding model downloads once on the first Part D run. It is the permitted Chroma ONNX version of all-MiniLM-L6-v2.

1. `python -m venv .venv`
2. `.\.venv\Scripts\Activate.ps1`
3. `python -m pip install -r requirements.txt`
4. `python generate_data.py`
5. `python scripts/audit_raw.py`
6. `python scripts/part_a.py`
7. `python scripts/run_sql.py`
8. `python scripts/part_b.py`
9. `python scripts/part_c.py`
10. `python scripts/part_d.py`

The scripts write the cleaned tables, SQLite database, trained models, metrics and required CSV/JSONL results under `data/` and `outputs/`. The audit and SQL runner do not change the raw exports. The live API option is disabled by default; the project uses `mock_llm.py` without a key. To configure an OpenAI-compatible live endpoint, set `LLM_MODE=live`, `LLM_API_KEY`, and optionally `LLM_URL` in the environment. Never put credentials in this repository.

The environment was rebuilt with Python 3.12 and the versions in `requirements.txt`: pandas 3.1.1, NumPy 2.4.6, scikit-learn 1.9.1, joblib 1.6.0, Pydantic 2.14.4, LangChain Core 1.8.4, and ChromaDB 1.5.9. Retrieval uses Chroma's ONNX MiniLM embedding function, so PyTorch and sentence-transformers are not required.

To preserve the existing cleaned CSV files and SQLite database, the exact-version Part A verification was run in a separate working copy. The cleaned table values matched the existing files row-for-row, and the SQL checkpoints matched the reference results.

## Part A

### Raw-data audit

Pandas types and null checks for raw `subscribers.csv` (2,415 × 17):

| Column | dtype | Missing | Missing % |
|---|---:|---:|---:|
| subscriber_id | object | 0 | 0.000 |
| city | object | 0 | 0.000 |
| plan_id | object | 0 | 0.000 |
| tenure_months | int64 | 0 | 0.000 |
| age | float64 | 99 | 4.099 |
| payment_mode | object | 116 | 4.803 |
| auto_renew | object | 0 | 0.000 |
| add_on_count | int64 | 0 | 0.000 |
| monthly_recharge_inr | int64 | 0 | 0.000 |
| hours_watched_per_week | float64 | 0 | 0.000 |
| hd_hours_per_week | float64 | 0 | 0.000 |
| sports_hours_per_week | float64 | 0 | 0.000 |
| channels_watched | int64 | 0 | 0.000 |
| support_calls_90d | int64 | 0 | 0.000 |
| closure_request_logged | object | 0 | 0.000 |
| next_cycle_recharge_inr | float64 | 516 | 21.366 |
| churned | int64 | 0 | 0.000 |

Raw `recharges.csv` has 13,055 rows and 6 columns. All six columns have 0 missing values (0.000%); the per-column audit is below.

| Column | dtype | Missing | Missing % |
|---|---:|---:|---:|
| recharge_id | object | 0 | 0.000 |
| subscriber_id | object | 0 | 0.000 |
| recharge_date | object | 0 | 0.000 |
| amount_inr | object | 0 | 0.000 |
| status | object | 0 | 0.000 |
| channel | object | 0 | 0.000 |

| Raw check | Subscribers | Recharges |
|---|---:|---:|
| Exact duplicate rows | 15 | 60 |
| Distinct IDs | 2,400 subscribers | 12,995 recharge IDs |
| Other issues | 99 blank ages; 6 ages outside 10–100; 116 blank payment modes; 22 city spellings; 6 auto-renew spellings; 516 blank next-cycle values | 366 nonnumeric amounts; 6 status spellings; 10 rows for unknown subscribers |

### Cleaning and database

Subscriber duplicates were removed, leaving 2,400 unique subscribers. City values were trimmed, lower-cased for matching, and standardized to Chennai, Mumbai, Bengaluru, Delhi, Hyderabad, Pune, or Kolkata; Bangalore, Bombay, Madras, Calcutta, New Delhi, and Hyd map to their canonical city. Auto-renew values were standardized to Yes/No. Six impossible ages were set missing, in addition to the 99 already blank. No missing values were imputed in Part A: the 104 missing ages and 114 missing payment modes remain for downstream pipeline imputation. The cleaned churn count is 514/2,400 (21.42%).

Among the 2,400 retained subscriber rows, 892 city strings and 695 auto-renew values changed during standardization; six invalid ages became missing. In recharges, cleaning removed 60 duplicate rows and 10 orphans, normalized 5,099 retained status strings, rebuilt 364 amounts, and parsed all 12,985 retained dates (none required a visible text-format change because they were already ISO dates).

Recharge duplicates were removed (60 rows), then the 10 orphan subscriber rows were removed, leaving 12,985 rows. Status values were lower-cased. The 364 nonnumeric recharge amounts were replaced with that subscriber’s monthly recharge amount. Dates were parsed and stored in ISO format. The clean recharge status counts are 11,442 success, 1,422 failed, and 121 pending; successful recharge value totals INR 6,457,573. `plans.csv` was copied without changes. The three clean tables are stored in `data/clean/` and in the `subscribers`, `recharges`, and `plans` SQLite tables in `data/tataplay.db`.

| Clean subscribers by city | Count | | Auto-renew | Count |
|---|---:|---|---|---:|
| Mumbai | 524 | | No | 1,355 |
| Delhi | 436 | | Yes | 1,045 |
| Chennai | 391 | |  |  |
| Bengaluru | 386 | |  |  |
| Hyderabad | 262 | |  |  |
| Pune | 245 | |  |  |
| Kolkata | 156 | |  |  |

### SQL results

| Plan | Successful recharge total (INR) | Average (INR) | Distinct subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

The pandas groupby sum agrees with the SQL totals (for example, Premium is INR 1,471,199). The LEFT JOIN query finds 76 subscribers with no successful recharge; 68 have zero tenure. An INNER JOIN would discard subscribers with no matching successful recharge before the result is formed, so those 76 disappear silently. For a single top spender per city, `ROW_NUMBER()` is appropriate because it always selects one deterministically; `RANK()` and `DENSE_RANK()` preserve tied leaders and can return several rows.

| City | Subscribers with rank 1 | Rows with row_number 1 |
|---|---:|---:|
| Bengaluru | 10 | 1 |
| Chennai | 10 | 1 |
| Delhi | 5 | 1 |
| Hyderabad | 5 | 1 |
| Kolkata | 2 | 1 |
| Mumbai | 6 | 1 |
| Pune | 4 | 1 |

Kolkata’s first four ranked rows are TP00074 (INR 6,876; ranks 1/1/1), TP00917 (INR 6,876; 1/1/2), TP00143 (INR 6,582; 3/2/3), and TP01355 (INR 6,582; 3/2/4). TP00010 has five successful recharges:

| Recharge | Date | Amount (INR) | Running total (INR) |
|---|---|---:|---:|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

## Part B

### Prediction framing and data split

| Question | Answer |
|---|---|
| Decision | Which subscribers should receive a retention contact before April churn? |
| Who acts | The retention desk prioritizes likely churners and offers support or an approved retention deal. |
| Target | `churned` |
| Target type | Binary category (0 stays, 1 churns) |
| Error cost | INR 1,200 per missed churner; INR 300 per unnecessary offer |

The class balance is 514 churners out of 2,400 (21.42%). The three-way stratified split is 1,440 train / 480 validation / 480 test, with 308 / 103 / 103 churners. Training fits preprocessing and candidate models; validation compares models and chooses the cost-minimizing threshold; the test set is held until that choice is fixed and is evaluated once.

`n_success_6m`, `n_failed_6m`, and `recency_days` are calculated from recharges dated through 2026-03-31. Recency is missing for 76 subscribers; subscribers with no recharge rows receive zero for both counts. The model has 12 numeric and 4 categorical features. `closure_request_logged` (recorded while leaving) and `next_cycle_recharge_inr` (known after the next cycle) are excluded because they are unavailable at prediction time.

### Leakage and preprocessing

| Validation experiment | Accuracy | Churn F1 |
|---|---:|---:|
| With both leakage columns | 0.983 | 0.961 |
| Without leakage columns | 0.823 | 0.514 |

The high leaky score uses information recorded during or after the event the model is meant to predict. A real retention desk would not have these values when it needs to act, so the score cannot be shipped as a forward-looking result.

The numeric pipeline uses median imputation then standard scaling; the categorical pipeline uses most-frequent imputation then one-hot encoding with unknown categories ignored. It is fitted on training rows only and emits 31 columns. Its learned median age is 38.0; the training scaler’s mean tenure is 22.653 months versus 22.46 over all subscribers because only the training subset is used to fit it. The transformed training matrix contains no missing or nonfinite values.

### Validation model comparisons

| Model | Train accuracy | Validation accuracy | Precision | Recall | Churn F1 |
|---|---:|---:|---:|---:|---:|
| Always stays | — | 0.785 | — | — | 0.000 |
| Logistic regression | — | 0.833 | 0.646 | 0.495 | 0.560 |
| Unrestricted decision tree | 1.000 | — | — | — | 0.459 |
| Random forest | 1.000 | — | — | — | 0.514 |

| Tree depth | Train accuracy | Validation churn F1 |
|---:|---:|---:|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

The widening training-to-validation gap shows that deeper trees fit training details that do not generalize. A greedy tree repeatedly picks the locally best split, which can isolate noise and small groups as depth grows.

### Cross-validation and cost threshold

Both grid searches use 5-fold stratified CV (shuffle, seed 42) on training data only. Logistic regression tests 5 C values (25 fits); the random forest tests 45 combinations (225 fits). Logistic regression’s best C is 100, mean CV F1 0.507 (std 0.035). The forest’s best settings are 100 trees, depth 8, and 5 features, mean CV F1 0.439 (std 0.061). Logistic regression varies less across folds, which makes its estimated performance more consistent; the forest still wins on validation cost.

| Tuned model | Validation threshold | Validation cost (INR) |
|---|---:|---:|
| Logistic regression | 0.20 | 56,400 |
| Random forest | 0.30 | 53,100 |

The threshold sweep tests 0.10 through 0.90 in 0.05 steps and minimizes `1,200 × missed churners + 300 × needless offers` on validation only. The forest is selected using that validation cost. Its test cost is higher than logistic regression’s on this split, but the selection rule is based on validation evidence and the forest’s test metrics satisfy the required bars.

| Test policy/model | TN | FP | FN | TP | Precision | Recall | F1 | Cost (INR) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No action | — | — | 103 | 0 | — | 0.000 | 0.000 | 123,600 |
| Offer everyone | 0 | 377 | 0 | 103 | 0.214 | 1.000 | 0.353 | 113,100 |
| Logistic regression (0.20) | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |
| Random forest (0.30) | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | 54,900 |

The selected forest costs 44.4% of the no-action policy and has recall 0.718 and F1 0.607. Logistic regression is easier to explain through signed coefficients, while the forest gives a stronger validation cost here; the retention team can use the feature-importance ranking to explain the main drivers. No imputer, scaler, encoder, or threshold search used test rows. `outputs/churn_model.joblib` reloads with identical test predictions, and `outputs/test_scores.csv` contains 480 subscribers with ID, probability, and true label.

Using the pipeline feature names, the leading forest features are `support_calls_90d` (0.196; support calls), `recency_days` (0.091; recharge recency), `tenure_months` (0.082; tenure), `n_success_6m` (0.079; successful recharges), and `hd_hours_per_week` (0.067; HD viewing hours). Logistic coefficients are positive for `support_calls_90d` (+1.075), negative for `tenure_months` (−0.511), and positive for `n_failed_6m` (+0.211): more recent support problems and failed payments raise estimated risk, while longer tenure lowers it.

## Part C

### Segmentation

K-means uses standardized tenure, weekly viewing hours, and monthly recharge amount; it is fit for K=2–8 with 10 starts and seed 42. Inertia falls when K increases because more centroids can reduce within-cluster distance; K=2 has the strongest silhouette here because two broad groups are relatively separated. Neither metric alone chooses a useful business segmentation: K=4 gives interpretable profiles while retaining the visible elbow.

| K | Inertia | Silhouette |
|---:|---:|---:|
| 2 | 3,728.2 | 0.420 |
| 3 | 2,813.0 | 0.346 |
| 4 | 2,193.9 | 0.340 |
| 5 | 1,781.1 | 0.343 |
| 6 | 1,502.5 | 0.344 |
| 7 | 1,292.8 | 0.364 |
| 8 | 1,191.4 | 0.336 |

| Segment name | Size | Mean tenure (months) | Mean hours/week | Mean monthly recharge (INR) | Churn rate | Action |
|---|---:|---:|---:|---:|---:|---|
| Steady Families | 593 | 23.6 | 7.1 | 301.33 | 22.4% | Check payment friction and offer a right-sized plan. |
| Value Viewers | 543 | 34.2 | 22.2 | 559.73 | 13.4% | Maintain value with relevant add-ons. |
| Premium Engaged (Premium) | 480 | 34.2 | 33.6 | 942.32 | 10.6% | Protect service quality and recognize loyalty. |
| At-Risk Newcomers (At-Risk) | 784 | 6.3 | 14.9 | 513.51 | 32.8% | Provide early onboarding and proactive support. |

Segment IDs are arbitrary labels with no ranking. The new subscriber (4 months, 15 hours/week, INR 520/month) scales to (−1.206, −0.323, −0.143). Its centroid distances for IDs 0–3 are 1.708, 2.094, 3.117, and 0.153, so hand calculation assigns it to At-Risk Newcomers (ID 3), matching `KMeans.predict`.

### Collinearity and spend prediction

| Correlated feature pair | Correlation |
|---|---:|
| Weekly hours – HD hours | 0.979 |
| Weekly hours – sports hours | 0.947 |
| Weekly hours – channels | 0.938 |
| HD hours – sports hours | 0.927 |
| HD hours – channels | 0.921 |

Sports hours and channels correlate at 0.891, below the 0.9 cutoff. Spend prediction uses the 1,886 subscribers who stayed, with 1,508 train and 378 test rows. Each pipeline scales its seven features. Ridge and Lasso choose alpha by 5-fold CV over the required grid.

Full viewing-feature correlation matrix:

| | Hours/week | HD hours | Sports hours | Channels |
|---|---:|---:|---:|---:|
| Hours/week | 1.000 | 0.979 | 0.947 | 0.938 |
| HD hours | 0.979 | 1.000 | 0.927 | 0.921 |
| Sports hours | 0.947 | 0.927 | 1.000 | 0.891 |
| Channels | 0.938 | 0.921 | 0.891 | 1.000 |

| Model | Best alpha | CV R² | Test R² | Test MAE (INR) | Test RMSE (INR) |
|---|---:|---:|---:|---:|---:|
| Linear regression | — | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Lasso | 0.1 | 0.9941 | 0.9930 | 20.11 | 24.65 |

Lasso's exact zero coefficients are `tenure_months`, `hours_watched_per_week`, and `channels_watched`. These variables overlap strongly with other viewing measures, so the model can explain much of the same variation with fewer coefficients. Lasso penalizes coefficient size and can set redundant predictors to exactly zero while retaining one representative signal. In five 80% training subsamples, the population standard deviation of the standardized `hours_watched_per_week` coefficient is 1.945 for linear regression and 0.896 for Ridge. That drop shows how correlated predictors make individual linear coefficients unstable; regularization improves stability even when overall prediction remains similar.

### Revenue at risk

For each test subscriber, predicted next-cycle recharge is multiplied by the saved churn probability; the 15 largest values are in `outputs/retention_priority.csv`. Their total estimated revenue at risk is INR 8,716.53, and 12 of the 15 actually churned. This list uses test subscribers whose outcomes are already known, so it demonstrates the ranking method and is not a forward-looking evaluation.

## Part D

Part D uses `mock_llm.py` for every language-model call and ChromaDB’s ONNX MiniLM L6 v2 embedding function for policy retrieval. Outputs and run metrics are saved in `outputs/part_d_metrics.json`, `ticket_classification.csv`, `ticket_extractions.jsonl`, `rag_eval.csv`, and `retention_briefs.jsonl`.

### Chat client and prompts

`call_llm` sends the requested model, messages, temperature, and token limit with bearer and JSON headers. It returns content only for status 200, retries status 429 up to three times using 0.05, 0.10, and 0.20 second waits, raises for other failures, and records `finish_reason` so a length-truncated response is visible. The optional live mode uses `LLM_MODE=live`, `LLM_API_KEY`, and optional `LLM_URL`; no key is stored in code.

| Client demonstration | Result |
|---|---|
| Missing Authorization | HTTP 401 |
| Wrong URL | HTTP 404 |
| `max_tokens=3` | `finish_reason="length"` |
| “What is my name?” without prior context | “I do not know your name.” |
| Same question with the Asha exchange in the message history | “Your name is Asha.” |
| 30 simple calls after reset | 3 recovered rate limits; 33 POST calls total |

For the readable 146 tickets, the weak system prompt is `TICKET CLASSIFIER. Classify the ticket.` The zero-shot prompt identifies the assistant role, the four labels, the single-label response format, and the rule not to invent labels. The few-shot prompt adds all 13 supplied examples using `Ticket: …` and `Label: …` lines. The chain uses `ChatPromptTemplate`, a plain function that converts messages for the client, and `StrOutputParser`.

| Classifier prompt | Valid labels | Correct | Accuracy | Recovered 429s |
|---|---:|---:|---:|---:|
| Weak | 0/146 | 0 | 0.00% | 18 |
| Strong zero-shot | 146/146 | 123 | 84.25% | 18 |
| Few-shot | 146/146 | 142 | 97.26% | 18 |

The four remaining few-shot errors all contain two intents. T0041 combines a completed recharge with a plan move; T0094 combines cancellation with picture freezing; T0110 and T0136 reject cancellation while reporting no signal. A production classifier could detect multiple intents and return a primary label plus a secondary issue. It could route ambiguous mixed-intent tickets to a human reviewer. Chain-of-thought prompting may be worth the added tokens when a difficult case needs an auditable, multi-step rationale. It is unnecessary here because this fixed-label task reaches 97.26% few-shot accuracy, and the rationale would not change the routing or response.

### Structured extraction

The `TicketRecord` Pydantic schema requires an optional subscriber ID, category from billing/signal/plan_change/cancellation/other, urgency 1–5, and a refund boolean. Pydantic converts urgency string `"3"` to integer `3`; urgency 9 fails on `urgency` with error type `less_than_equal`; category `refund` fails on `category` with error type `literal_error`.

The prompt starts with `TICKET EXTRACTOR`, includes parser format instructions, and sends the exact ticket text as the user message. A parse/schema error is sent back as a `VALIDATION ERROR` with the failed reply; up to two retries are attempted. The 150 ticket run yielded 118 valid first tries, 28 valid after one retry, and 4 `manual_review` records (the four unreadable `...` tickets). There were 32 initial failures: 16 non-JSON replies (12 wrapped in chatty text and 4 unreadable tickets) and 16 schema-invalid JSON replies (6 urgency values of 7 and 10 unsupported categories). Rate limiting was recovered on 23 calls. Of 146 valid records, 31 request a refund and 75 have a null subscriber ID. In production, manual-review tickets should enter a support queue with the original ticket and failure reason; they should not be silently dropped or answered from an invalid record.

### Policy retrieval and grounded answers

Policy text is split into 400-character chunks with 60-character overlap. Starts advance by 340 characters, giving 13 chunks total: cancellation 2, plan change 3, recharge/refund 3, retention offers 3, and technical support 2. Chroma uses cosine distance and reports similarity as `1 − distance`; each chunk has a stable ID and source/chunk metadata.

| Retrieval result | Value |
|---|---:|
| Answerable questions with correct file in top 3 | 12/12 |
| Answerable questions with correct top-1 file | 12/12 |
| Answerable top-1 similarity | 0.334–0.637 (mean 0.514) |
| Keyword baseline top-1 accuracy | 9/12 |
| Grounded answers containing expected fact | 12/12 |
| Unanswerable questions returning the exact fallback | 4/4 |
| Unique answers from the ungrounded prompt | 1 (the same invented answer for all 16) |

| Unanswerable question | Top-1 similarity |
|---|---:|
| Who won the cricket world cup final? | 0.069 |
| Give me a recipe for paneer butter masala. | −0.047 |
| Does the company offer a student discount? | 0.295 |
| Is international roaming available on the mobile app? | 0.304 |

Meaning-based retrieval matches paraphrases such as “top-up money” to the policy’s “recharge amount,” while exact keyword overlap misses those wording changes. The roaming question comes closest to an answerable question because “mobile app” overlaps with a policy mention of app issues even though roaming is not documented.

The rejection threshold is 0.32, between the lowest answerable similarity (0.334) and highest unanswerable similarity (0.304). That margin is only 0.030, so borderline questions could flip on another embedding build. Below the threshold, `answer()` returns exactly `I don't have enough information to answer that.` without an LLM call; otherwise, the system prompt tells the model to use only the retrieved context. With an ungrounded system prompt, all questions receive the same confident invented response.

| Chunk setting | Total chunks | Answerable expected facts in top 3 | Grounded answers with expected fact |
|---|---:|---:|---:|
| size 400, overlap 60 | 13 | 12/12 | 12/12 |
| size 200, overlap 30 | 25 | 11/12 | 8/12 |

Smaller chunks sometimes separate the question’s key detail from its qualifying policy condition or split a sentence at the boundary. That makes the top results less complete, so a grounded answer has less support even when the right policy file was retrieved.

### Retention briefs

`copilot.py` exposes `build_brief(subscriber_id)`. The feature builder reads the subscriber and recharge rows from SQLite, calculates the same six-month features used for churn training, converts SQL `NULL` values to missing values, and rescoring is checked against the saved probability to four decimals. The brief uses the matching segment and top three policy chunks; Pydantic checks the returned subscriber, risk band, and source file.

All 15 briefs were valid and consistent. Risk bands were 14 High and 1 Medium. Action counts were 4 auto-renew setup calls with a 7-day grace extension, 4 loyalty discounts of 15% on the next three recharges, 6 free add-on packs for two months, and 1 “No retention offer applies” result. Every brief cites `retention_offers_policy.txt`.

| Rule from the retention policy | Resulting recommendation |
|---|---|
| High risk and at least 3 failed recharges in six months | Auto-renew setup call and 7-day grace extension, instead of a discount |
| Otherwise High risk and tenure at least 12 months | 15% loyalty discount on the next three recharges |
| Otherwise High risk | Free add-on pack for two months |
| Medium or Low risk | No retention offer |

## Limitations and Next Steps

- All records and policy text are synthetic; real customer behavior and rules may differ.
- The label covers one April 2026 month, so seasonal and longer-term churn patterns are not tested.
- The deterministic local mock does not represent the language quality, latency, or failure modes of a production LLM.
- The revenue-at-risk list is ranked on a held-out test set after its outcomes are known; it is a method illustration, not a prospective campaign evaluation.
- The retrieval rejection threshold separates the observed answerable and unanswerable similarity scores by a narrow margin, so borderline questions may flip under another embedding build.
- The spend model estimates next-cycle recharge well on this synthetic split, but its performance has not been measured on a later time period.

Next steps are to validate on a later observation window, test human-reviewed support responses, monitor drift and calibration, and compare interventions with a controlled retention experiment.

# LendingClub Credit-Risk Decisioning: Decision Trees, Random Forests, Gradient Boosting and Logistic Regression

[![Open the live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://lendingclub-credit-risk-f8yhg4ertqeeuaxkzzuqh3.streamlit.app)

An end-to-end, leak-free and explainable credit-risk study on **611,816 LendingClub personal loans**. Two decision trees estimate each applicant's **probability of default (PD)** and **loss given default (LGD)** from information available on the day they apply. The estimates are turned into **expected profit**, and approval and loan-picking strategies are judged by the **profit the loans actually made** on a year the models never saw. The models are served through a **FastAPI service** and a **Streamlit demo page**, and every decision comes with up to four plain-English reasons. A pre-registered challenge then pits **random forests** against the trees: under a rule fixed before training, the forests ranked risk and picked loans better on the unseen year. A second contest adds **logistic regression** (ridge and lasso), **gradient boosting** with risk-direction constraints and **KNN** to answer one question: which model should score applications in real time? Gradient boosting ranked risk and picked loans best of all the models, but it cannot explain its decisions without an extra method, so the API and the live demo now serve the random forest, the most accurate model that explains itself.

**▶ Try it live:** [lendingclub-credit-risk-f8yhg4ertqeeuaxkzzuqh3.streamlit.app](https://lendingclub-credit-risk-f8yhg4ertqeeuaxkzzuqh3.streamlit.app). Fill in a loan application and see the decision, the numbers behind it and the reasons. The demo runs on free hosting, so if nobody has opened it for a while, click the wake-up button and wait about a minute.

> Every modelling choice was made on 2014 loans and written to a file **before** the 2015 test loans were scored, once.

**Contents:** [Highlights](#highlights) · [See it working](#see-it-working) · [Problem](#the-problem) · [Data](#data) · [Pipeline](#pipeline) · [Methods](#methods) · [Results](#results) · [Scorecard](#scorecard-against-the-project-brief) · [Lessons](#lessons) · [Limitations](#limitations) · [Next steps](#next-steps) · [Repository](#repository-structure) · [How to run](#how-to-run)

---

## Highlights

- **Leak-free, out-of-time design.** Trained on 2010–2013, tuned on 2014, tested once on 282,787 loans from 2015. An automated check stops the code if any input column was recorded after a loan was issued.
- **Risk ranking.** The PD tree, using application data only, scores ROC-AUC **0.630** on 2014 and **0.627** on 2015. A challenger tree that also sees LendingClub's interest rate reaches **0.666**, against **0.679** for LendingClub's own sub-grade.
- **Calibrated probabilities.** Isotonic calibration, chosen in a fair contest of three methods, brings PDs to within about **2 percentage points** of the actual default rate in every risk decile (2014).
- **Judged in dollars, not accuracy.** No approval cut-off beat approving everyone: **$180.5M** realised profit in 2014 and **$229.9M** in 2015. On loans LendingClub had already approved and priced, every grade and every model-defined slice was profitable. A naive "approve if expected profit > 0" rule **lost $1.3M** through adverse selection.
- **The investor's problem.** With money for only 25% of the 2014 loan dollars, picking by the trees earned a **10.3–10.4%** return against **8.8%** for random picking. In 2015 a shift in how risk was priced reversed most of this; among the trees, **only the challenger beat random picking at every budget in both years** (both random forests did too).
- **Random forest vs decision tree.** Both random forests beat their trees on every 2015 measure, under a three-test rule fixed before any forest was trained. Forest v1 lifts ROC-AUC from **0.627 to 0.656** (95% bootstrap interval of the gain: +0.027 to +0.031) and earned **$5.6M more** than PD tree v1 at a 25% budget. The forest challenger (**0.680**) matches LendingClub's own sub-grade (0.679). The price: a 12–22 MB model, about 50 ms per application and less exact reasons.
- **Which model for real-time scoring?** Under a second rule fixed before training, **gradient boosting** won among application-data models and beat PD tree v1 on every 2015 test: ROC-AUC **0.6269 → 0.6605** (95% interval of the gain: +0.0315 to +0.0351) and **$8.8M more** at a 25% budget, in a 0.3 MB file that can never raise an applicant's risk when their FICO score improves (the tree did for 13.3% of applicants). It cannot give decline reasons with the existing code, so the API and the live demo now serve **Forest v1** (notebook 09), at a known cost of about 0.004 ROC-AUC and $2.3–3.2M per budget. A **3 KB logistic regression** ranked only 0.0032 behind the 12 MB forest.
- **Explainable decisions.** Every declined applicant receives 1–4 plain-English reasons. The tree takes them from the applicant's own path (**14,148 of 14,148** in the 2015 demonstration); the served forest quotes the applicant's own values, shows only effects of at least 0.5 points, and still explained **14,140 of 14,140** demonstration declines.
- **Ready to use.** A FastAPI service and a Streamlit demo serve **Forest v1**, and the demo is [live online](https://lendingclub-credit-risk-f8yhg4ertqeeuaxkzzuqh3.streamlit.app) with a switch to compare it with the tree. One decision, reasons included, takes about 0.2 seconds on a laptop. Sending all **282,787** test loans through the API's input format reproduced the tested PD, LGD and expected profit **exactly**, for the tree (notebook 06) and for the forest (notebook 09): no training-serving skew.

## Project status

- [x] Problem statement and plan
- [x] 01 · Load and filter the data
- [x] 02 · Leakage audit and EDA
- [x] 03 · Features and tuned PD tree
- [x] 04 · Calibration, LGD and expected profit
- [x] 05 · Approval policies, fixed-budget comparison, 2015 test and reason codes
- [x] 06 · Serving: skew check, FastAPI service and Streamlit demo
- [x] 07 · Random forest vs decision tree: pre-registered comparison and one-time 2015 test
- [x] 08 · More model families: logistic regression, gradient boosting and KNN; which model for real-time scoring
- [x] 09 · Serving Forest v1: checks, serving bundle, and the API and demo switched to the forest (with a switch back to the tree for comparison)

---

## See it working

**The demo page** ([open it live](https://lendingclub-credit-risk-f8yhg4ertqeeuaxkzzuqh3.streamlit.app), or run `streamlit run app/demo.py` locally): fill in an application on the left; the decision, the numbers behind it and the reasons update as you type. It serves Random forest v1, and the switch at the top shows the previous decision tree's answer for the same application. Below: the stretched applicant, referred with four reasons.

![Streamlit demo](docs/demo.png)

**The API's home page** (`uvicorn app.api:app --reload`, then http://127.0.0.1:8000): two worked examples scored live by Forest v1, with links to the interactive docs.

![API home page](docs/home_page.png)

**One request and its answer** (`POST /score`, the stretched applicant):

```json
{
  "loan_amount": 20000, "interest_rate": 7.0, "purpose": "credit_card",
  "annual_income": 32000, "debt_to_income": 30.0, "fico_score": 665, "employment_years": null,
  "home_ownership": "RENT", "income_verification": "Not Verified", "credit_history_years": 4.0,
  "inquiries_last_6_months": 3, "delinquencies_last_2_years": 1, "months_since_last_delinquency": 10,
  "public_records": 0, "bankruptcies": 0, "total_credit_accounts": 9, "revolving_balance": 9000,
  "credit_card_utilisation": 85.0
}
```

```json
{
  "decision": "refer",
  "decision_note": "Expected return -14.0% is below the 0.0% cut-off",
  "probability_of_default": 0.3746,
  "loss_given_default": 0.559,
  "interest_if_repaid": 2231.51,
  "expected_loss": 4188.24,
  "expected_profit": -2792.7,
  "expected_return": -0.1396,
  "risk_band": 10,
  "expected_return_percentile": 0.0,
  "reasons": [
    {"reason": "loan amount is 62% of annual income", "raises_default_rate_by_points": 2.7},
    {"reason": "FICO score of 665", "raises_default_rate_by_points": 2.4},
    {"reason": "3 credit inquiries in the last 6 months", "raises_default_rate_by_points": 2.1},
    {"reason": "years in the current job not given", "raises_default_rate_by_points": 1.7}
  ],
  "model_version": "forest_v1"
}
```

The typical applicant from the API's docs is approved: probability of default 7.8%, expected profit $1,816 (15.1%), risk band 2, and no feature raises its default rate by 0.5 points or more, so it has no reasons.

---

## The problem

An online lender has to decide, when someone applies, whether to approve an unsecured personal loan. A loan that defaults loses about half of what was lent; a good applicant who is wrongly declined costs the lender the interest it would have earned.

The project answers two questions:

1. **The lender's question: approve or decline?** Using only application-day information, estimate PD and LGD, combine them into expected profit, and find the approval rule that earns the most on loans the model has never seen.
2. **The investor's question: which loans to fund?** LendingClub's investors could not fund every approved loan. With a fixed budget, which way of picking loans earns the best return per dollar?

Both are compared with simple benchmarks: approve everyone, LendingClub's own grades, highest interest rate first, and random picking.

---

## Data

Source: [All Lending Club loan data](https://www.kaggle.com/datasets/wordsforthewise/lending-club) on Kaggle, file `accepted_2007_to_2018Q4.csv.gz` (374 MB). The data is not stored in this repository: download it and place it in `data/raw/`.

| Step | Loans |
| --- | --- |
| Accepted loans in the Kaggle file, 2007–2018 | ≈ 2.26 million |
| 36-month loans issued 2010–2015 with a final outcome | **612,055** (13.9% defaulted) |
| Individual applications only (239 joint applications removed, all from 2015) | **611,816** |

- **Target:** `default = 1` for *Charged Off* and *Default*, `0` for *Fully Paid*.
- **Why 36-month loans from 2010–2015:** every one of them had time to finish before the data ends in 2018, so no loan's outcome is cut short.

**Out-of-time split.** The model learns from the past and is tested on the future, as it would be in production:

| Split | Issue years | Loans | Default rate | Used for |
| --- | --- | --- | --- | --- |
| Train | 2010–2013 | 166,459 | 12.39% | Growing and pruning the trees |
| Validation | 2014 | 162,570 | 13.73% | Tuning, calibration, cut-offs, every choice |
| Test | 2015 | 282,787 | 14.88% | One final check, after every choice was frozen |

Risk rose every year, so the models always face a riskier future than the one they learned from.

**Excluded on purpose**

- loans still running, because their outcome is not known yet
- 690 loans from 2010 marked "Does not meet the credit policy", which were issued under an older policy
- joint applications (239, all in 2015), which follow a different decision process
- every column recorded after a loan was issued, such as payments received, which would leak the outcome

**Column roles** (from the leakage audit in notebook 02)

| Role | Columns |
| --- | --- |
| Model input: loan | `loan_amnt`, `purpose` |
| Model input: applicant | `annual_inc`, `dti`, `home_ownership`, `verification_status`, `emp_length` → `emp_years` + `emp_length_missing` |
| Model input: credit report | FICO range → `fico`, `earliest_cr_line` → `credit_history_months`, `inq_last_6mths`, `delinq_2yrs`, `mths_since_last_delinq`, `total_acc`, `revol_bal`, `revol_util`, `pub_rec`, `pub_rec_bankruptcies` |
| Engineered | `loan_to_income` = loan amount ÷ annual income |
| Benchmark and profit only | `grade`, `sub_grade`, `int_rate`, `installment` (`int_rate` is also an input to the challenger tree) |
| **Never an input:** recorded after issue | `funded_amnt`, `total_pymnt`, `total_rec_prncp`, `total_rec_int`, `total_rec_late_fee`, `recoveries`, `collection_recovery_fee`, `last_pymnt_amnt`, `last_fico_range_high/low` |
| Not an input | `id`, `issue_d`, `loan_status`, `term`, `addr_state` (location is kept out on purpose) |

---

## Pipeline

```mermaid
flowchart LR
    raw["Kaggle file<br/>≈2.26M accepted loans"] --> n01["01 · Load and filter<br/>612,055 loans"]
    n01 --> n02["02 · Leakage audit, EDA<br/>column roles, time split"]
    n02 --> n03["03 · PD tree<br/>160 trees tuned on 2014"]
    n03 --> n04["04 · Calibration, LGD,<br/>expected profit"]
    n04 --> n05["05 · Policies, budget test,<br/>frozen 2015 test, reasons"]
    n05 --> n06["06 · Serving<br/>FastAPI and Streamlit"]
    n05 --> n07["07 · Random forest<br/>vs decision tree"]
    n07 --> n08["08 · More model families<br/>logistic, boosting, KNN"]
    n06 --> n09["09 · Serve Forest v1<br/>API and demo"]
    n07 --> n09
```

How one application is scored by the served model, Forest v1:

```mermaid
flowchart LR
    app["Application<br/>19 features"] --> pdt["Random forest v1<br/>150 trees, 211,693 leaves"]
    pdt --> cal["Platt calibration"] --> pd["PD"]
    app --> lgdt["LGD tree<br/>depth 4, 15 leaves"] --> lgd["LGD"]
    app --> loan["Loan formula<br/>amount, rate, 36 months"] --> int["Interest if repaid"]
    pd --> ep["Expected profit<br/>(1 − PD) × interest − PD × LGD × amount"]
    lgd --> ep
    int --> ep
    pdt --> why["Reasons: each feature's net effect<br/>over the 150 trees, at least 0.5 points"]
    ep --> dec["Approve, pick or decline"]
    why --> dec
```

| Notebook | What it does | Key outputs |
| --- | --- | --- |
| `01_load_and_filter` | Reads the 374 MB file in 200,000-row chunks, keeps 40 columns in named groups, keeps 36-month loans from 2010–2015 with a final outcome, and runs sanity checks | 612,055 loans × 42 columns |
| `02_leakage_audit_and_eda` | Gives every column a role, demonstrates leakage, sets the time split and the benchmark, engineers features, charts default rates by decile and category, checks missing values, and ranks single features by ROC-AUC | Honest baseline 0.615; sub-grade benchmark 0.660; decision log |
| `03_features_and_pd_tree` | One-hot + tree pipeline; tests `mort_acc` two ways; tunes 160 trees on 2014; impurity and permutation importance; the tree's first rules and picture; calibration check | PD tree v1: ROC-AUC 0.630, 177 leaves |
| `04_calibration_lgd_and_profit` | Calibration contest; LGD regression tree vs the average; interest from the loan formula; expected vs realised profit; a first money rule | Isotonic PDs; LGD ≈ 52%; "expected profit > 0" loses $1.3M |
| `05_policies_test_and_reasons` | Shared module; four approval policies; challenger tree with the interest rate; fixed-budget comparison; freeze; one-time 2015 test; reason codes | `policies_frozen.json`, `final_results.json` |
| `06_serving_api_and_demo` | Training-serving skew check on all 2015 loans; serving bundle; three example applications; how often the decision rule would refer; how to run the API and demo | `serving_bundle_v1.joblib`, `app/example_application.json` |
| `07_random_forest_vs_tree` | A random forest for each tree, built the same way; tuned on 2014 (24 settings, number of trees, calibration); a three-test rule fixed before training; one-time 2015 test with a paired bootstrap; size, speed and forest reason codes | `forest_frozen.json`, `forest_results.json`; both forests win |
| `08_more_model_families` | A champion rule fixed before training; preparation for linear models; logistic regression (ridge and lasso, 6 values of `C`), gradient boosting obeying 5 risk directions (16 settings) and KNN (k 25/100/400); calibration contest; linear, ridge and lasso regression for LGD; one champion per pair; freeze; one-time 2015 test with a paired bootstrap; size, speed, wrong-way moves and logistic reason codes | `more_models_frozen.json`, `more_models_results.json`; gradient boosting wins |
| `09_serve_forest_v1` | Checks the forest reproduces notebook 07's 2015 results; skew check on all 2015 loans; builds the compressed serving bundle (node default rates, risk-band deciles, expected-return quantiles, a 0.5-point minimum for reasons, model details); reload check; risk bands; reason counts; forest and tree on three applications; size and speed; scikit-learn version check for the hosted demo | `serving_bundle_forest_v1.joblib` (14.4 MB, in git) |

---

## Methods

### 1. Leakage control

- Every column was given a role before any model was trained (table above).
- **Demonstration (notebook 02):** a depth-4 tree on 13 honest numeric columns scores ROC-AUC **0.615** on 2014. The same tree with five post-issue columns added (`total_rec_prncp`, `total_pymnt`, `recoveries`, `last_pymnt_amnt`, `last_fico_range_high`) scores far higher. That score could never exist on application day.
- **Automated check (notebook 05):** an `assert` stops the notebook if any model input appears in the list of post-issue columns. Both models pass (19 and 20 inputs).

### 2. Features

- `fico` is the middle of the reported FICO range; `emp_years` comes from `emp_length`; `credit_history_months` is the months between the first credit line and the loan; `loan_to_income` is the loan amount ÷ annual income.
- **A blank employment length is a signal, not just missing data:** these borrowers default more, so `emp_length_missing` is kept as its own 0/1 flag.
- **Categories** (`purpose`, `home_ownership`, `verification_status`) are one-hot encoded inside the pipeline, learned from training loans only. Purposes with fewer than 1,000 training loans are merged, and categories never seen before go to the same "infrequent" group. That gives 19 features → **35 model columns**.
- **Missing numbers are left as they are:** scikit-learn (≥ 1.3) trees learn at each split which side missing values should go.
- **`mort_acc` was tested two ways.** It is mostly missing before 2012 because LendingClub had not started recording it, which describes the calendar rather than the borrower.
  - Option A (drop the column, 166,459 loans): ROC-AUC 0.6301.
  - Option B (keep it, 137,867 loans where it is recorded): 0.6320.
  - The rule fixed in advance required B to win by ≥ 0.002. It won by 0.0019, so **A was chosen**. B's small edge may come from its newer training loans rather than from `mort_acc`.

### 3. PD tree (`DecisionTreeClassifier`)

- **Grid:** `max_depth` {4, 6, 8, 10, 12} × `min_samples_leaf` {250, 500, 1000, 2000} × `ccp_alpha` {0, 0.00005} × `class_weight` {None, balanced}. That is 80 settings × 2 `mort_acc` options = **160 trees**.
- **Tuning:** each tree is fitted on 2010–2013 and scored on 2014, which acts as a single later fold instead of shuffled cross-validation.
- **Chosen:** depth 10, leaves of at least 250 loans, `ccp_alpha` 0.00005, balanced class weights, giving **177 leaves**. ROC-AUC is 0.6661 on training and 0.6301 on validation, a gap of only 0.036.
- The tree combines **pre-pruning** (depth, leaf size) with **post-pruning** (cost-complexity), and each leaf holds about 940 training loans on average.

### 4. Calibration

Balanced class weights count every default about 7 times during training, so the raw scores averaged **47.9%** against an actual **13.7%**. Three fixes were compared, each fitted on January–June 2014 (71,955 loans) and judged on July–December 2014 (90,615 loans):

- **Undo the weights:** logit(PD) = logit(score) + logit(12.4%). This is exact maths with nothing learned, but it cannot see drift.
- **Platt scaling:** logit(PD) = a × logit(score) + b, with a and b learned from 2014.
- **Isotonic regression:** any rising step function from score to probability, learned from 2014.

<details>
<summary>Calibration contest results (July–December 2014)</summary>

| Method | Average PD | Actual | Brier | Log loss | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Raw scores | 47.96% | 14.13% | 0.2427 | 0.6749 | 0.6297 |
| Undo the weights | 12.91% | 14.13% | 0.1185 | 0.3963 | 0.6297 |
| Platt scaling | 13.25% | 14.13% | 0.1184 | 0.3948 | 0.6297 |
| **Isotonic** | 13.23% | 14.13% | **0.1183** | **0.3946** | 0.6302 |

For reference, predicting the true July–December rate (14.13%) for everyone would score a Brier of 0.1213.

</details>

Isotonic won (lowest Brier) and was refitted on all of 2014.

### 5. Loss given default (`DecisionTreeRegressor`)

```
LGD = (funded_amnt − total_rec_prncp − recoveries + collection_recovery_fee) / funded_amnt
```

- **Training data:** defaulted loans only (20,622 in 2010–2013), with `criterion="squared_error"`, which is variance reduction. The tree still predicts for **every** applicant: *if this loan defaults, what share would be lost?*
- **Grid:** 40 settings (`max_depth` 2–8, `min_samples_leaf` 250–2000, `ccp_alpha` {0, 0.0001}), scored by MAE on 2014 defaults.
- **Rule from the brief:** use the tree only if it beats the training average.

### 6. Expected and realised profit

```
monthly payment     = amount × r / (1 − (1 + r)^−36),   r = yearly rate ÷ 12
interest if repaid  = 36 × monthly payment − amount
expected loss       = PD × LGD × amount
expected profit     = (1 − PD) × interest if repaid − expected loss
expected return     = expected profit ÷ amount
realised profit     = total_rec_prncp + total_rec_int + total_rec_late_fee + recoveries
                      − collection_recovery_fee − funded_amnt
```

- The payment formula reproduces LendingClub's own `installment` **within $1 for 100% of 2014 loans**.
- Expected profit deliberately ignores early repayment, fees, the time value of money and interest paid by defaulters before they stopped. Decisions are therefore always **judged by realised profit**, and expected profit only has to rank loans well.

### 7. Approval policies (tuned on 2014)

| Policy | Rule | Setting chosen on 2014 |
| --- | --- | --- |
| 1 · Approve everyone | Approve every application | None |
| 2 · Grade cut-off | Approve grades A to X | The best last grade (A–G) |
| 3 · PD tree v1 | Approve if expected return ≥ a cut-off | The cut-off, swept from 100% down to 30% approval in 1% steps, plus LGD tree vs average |
| 4 · Challenger | Same rule; PD tree that also sees `int_rate` | Tree settings (48 tuned) and the cut-off |

The challenger reflects an **investor's** decision on LendingClub. The interest rate was set when a loan was listed, before anyone funded it, so it is known in advance and is not a leak.

### 8. Fixed-budget comparison

An investor can fund only **25%, 50% or 75% of the loan dollars**. Each strategy sorts loans its own way and funds from the top until the budget runs out:

- safest grades first
- highest interest rate first
- PD tree v1 (highest expected return first)
- challenger (highest expected return first)
- random picking (the market average)

The score is **realised return per dollar** (profit ÷ dollars lent, over the loans' roughly three-year life). Ties are broken at random with a fixed seed, and nothing is tuned.

### 9. Pre-registration

Every policy, cut-off, model setting and budget rule was written to `models/policies_frozen.json` before 2015 was scored. The 2015 loans were then used once. Ties were broken by listing order and are documented: all four policies tied in 2014, so PD tree v1 is the reference tree policy.

### 10. Reason codes

1. Compute the **real (unweighted) default rate** of the training loans at every node of the PD tree.
2. Follow each declined applicant's path from root to leaf. Every split that moved them into a riskier node becomes a candidate reason, worth the **rise** in default rate.
3. Keep each feature once (at its biggest rise), rank by rise, and return **at most four**. This follows [Regulation B commentary](https://www.consumerfinance.gov/rules-policy/regulations/1002/Interp-9/): give the principal reasons, because more than four is unlikely to help the applicant.
4. An applicant with no risk-raising split is labelled "declined for pricing" (the interest does not cover the expected loss).

### 11. Shared code: `src/credit_risk.py`

Notebooks 05–08, the API and the demo import one module, so a loan is always scored exactly as it was tested.

| Function | Purpose |
| --- | --- |
| `split_loans` | Applies the modelling decisions and returns train / 2014 / 2015 |
| `make_pd_model` | One-hot encoder + decision tree pipeline |
| `fit_calibrator`, `apply_calibrator` | Undo-weights, Platt and isotonic calibration |
| `interest_if_repaid`, `loss_given_default`, `realised_profit` | The loan maths |
| `score` | PD, LGD, expected loss, expected profit and expected return for any table of applicants |
| `node_default_rates`, `reason_codes`, `describe_condition` | Plain-English reasons from each applicant's tree path |
| `POST_ISSUE`, `subgrade_rank` | The leakage list and LendingClub's benchmark order |
| `APPLICATION_FIELDS`, `application_features` | The API's plain field names and their conversion into model columns |
| `decide`, `risk_bands` | One call that turns applications into decisions, numbers, risk bands and reasons |
| `make_preprocessor`, `make_forest_model` | The trees' preparation, reused unchanged for the random forests |
| `forest_node_rates`, `forest_contributions`, `forest_reasons`, `describe_value` | Reasons from a forest: each feature's net effect over all its trees, quoted with the applicant's own value |
| `make_linear_preprocessor`, `make_logistic_model` | Preparation for linear models and KNN (median fill with "was missing" flags, log of money columns, scaling) and ridge- or lasso-style logistic regression |
| `make_boosting_model`, `RISK_DIRECTION` | Gradient boosting forced to follow five risk directions |
| `ChunkedKNeighborsClassifier`, `make_knn_model` | KNN that scores in batches of 20,000, so memory stays small |
| `linear_reference`, `linear_contributions`, `linear_reasons` | Reasons from logistic regression: weight × distance from the average applicant, shown as an odds multiplier |

### 12. Serving

Notebook 06 served PD tree v1. Notebook 09 switched the API and the demo to **Forest v1**, and the demo keeps the tree one click away for comparison.

- **Plain field names.** The API takes `loan_amount`, `fico_score`, `credit_history_years`, `employment_years` and so on; `application_features` converts them exactly as notebooks 02–03 did (years to months, loan-to-income, the missing-employment flag, merged home-ownership categories). Inputs are validated by pydantic: an impossible value such as a FICO score of 900 is refused with code 422.
- **Training-serving skew check.** All 282,787 loans from 2015 were rewritten in the API's format and scored through that route. For the tree (notebook 06) and for Forest v1 (notebook 09), PD, LGD and expected profit matched the tested scores for every loan, with a largest difference of zero.
- **Serving bundles.** Each model is served from one file, so the API and the demo never load the training data:
  - `serving_bundle_forest_v1.joblib` (14.4 MB, compressed; served): Forest v1, its Platt calibrator, the LGD tree, the training default rate of every node of every tree (for the reasons), the nine 2014 PD deciles (for risk bands), 2014 expected-return quantiles, the 0.5-point minimum for reasons and the model details.
  - `serving_bundle_v1.joblib` (0.1 MB): the same for PD tree v1, with the 2014 PD steps of its isotonic calibration.
  - `decide` recognises which model a bundle holds and gives the matching reasons; `describe_model` supplies the wording the API and the demo show.
- **Decision rule: approve or refer.** Approve when expected return reaches the cut-off (default 0%); otherwise **refer to an underwriter** with the reasons. The service never declines on its own, because no automatic decline rule beat approving everyone in the backtests.
- **Risk bands 1–10** place an applicant among 2014 borrowers by PD.
  - Forest v1: Platt calibration gives every applicant their own PD, so the bands are the 2014 deciles and each holds exactly 10% of 2014 loans (band 1: PD 0.3–5.7%, actual default rate 3.9%; band 10: PD 22.9–41.4%, actual default rate 26.5%).
  - Tree v1: isotonic calibration gives many applicants exactly the same PD, so each PD step takes the band of its middle percentile; every band holds between 6% and 13% of 2014 loans (band 1: PD 3.7–5.7%, band 10: 21.0–26.6%).
- **Forest reasons with a minimum.** A forest spreads small effects over many features, so without a minimum it lists four reasons for everyone, however small the last ones are. The served forest shows only effects of at least **0.5 points**.
- **Hosted demo.** Streamlit Community Cloud runs `app/demo.py` straight from this repository on Python 3.14. It installs the exact versions pinned in `app/requirements.txt` (scikit-learn 1.9.1, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, joblib 1.6.0, Streamlit 1.68.0), and it reads the two serving bundles, the only model files committed to git. They hold fitted models and summary numbers, not individual loan records.
  - Forest v1 was saved with scikit-learn 1.9.0. It loads in the pinned 1.9.1 with a harmless version warning, and the hosted demo gives the same results as the notebook.
  - After a push, Streamlit reloads only the files in `app/`. A change to `src/credit_risk.py` therefore needs a reboot of the hosted app (Manage app → Reboot app).
- **Endpoints:** `GET /` (plain-English home page with two worked examples), `POST /score`, `GET /health`, and interactive docs at `/docs` with built-in instructions and example applicants.

### 13. Random forest challengers (notebook 07)

Each tree faces a random forest built the same way: same features, years, LGD, calibration contest, approval policies and budgets. **Only the PD model changes.**

| Pair | Tree | Forest |
| --- | --- | --- |
| Application data only (the lender's model) | PD tree v1 | Forest v1 |
| Plus LendingClub's interest rate (the investor's model) | Challenger tree | Forest challenger |

- **Same pipeline, different last step.** `make_forest_model` reuses the trees' preparation and ends in a `RandomForestClassifier`. Missing values go straight in, as for the trees.
- **Tuned on 2014:**
  - Grid: `max_features` {`sqrt`, 0.5} × `min_samples_leaf` {25, 50, 100, 250, 500, 1000} × `class_weight` {none, `balanced_subsample`}, with 200 trees each, scored by 2014 ROC-AUC.
  - Out-of-bag scores were not used, because they come from a random split of the training years.
  - Leaf 25 was added before the freeze, when leaf 50 first won at the edge of the grid; 50 won again.
- **Number of trees:** grow 400, then keep the fewest whose 2014 ROC-AUC is within 0.0005 of the 400-tree forest.
- **Calibration:** Platt vs isotonic, fitted on January–June 2014 and judged by Brier score on July–December 2014.
- **The rule that picks the winner,** fixed in code before any forest was trained. On 2015 a forest replaces its tree only if all three hold:
  1. **Ranking:** a higher ROC-AUC, with the 95% paired-bootstrap interval of the gap above zero.
  2. **Money:** a higher realised return in at least 2 of the 3 budgets.
  3. **No harm:** its approval policy earns at least as much as approving everyone.
- **Freeze:** every choice and the rule were written to `models/forest_frozen.json` before 2015 was scored.
- **Paired bootstrap:** the 2015 loans are redrawn with replacement 200 times (seed 0). Both models are scored on the same redraw, and the middle 95% of the 200 differences is the interval.
- **Forest reason codes:** the tree method, applied to every tree.
  1. Each split on the applicant's path changes the real training default rate, and that change is credited to the split's feature.
  2. The credits are averaged over all the trees.
  3. The largest positive net effects become the reasons, quoted with the applicant's own value.

### 14. More model families (notebook 08)

The question: **which model should score applications in real time?** The same two pairs and the same fair contest as notebook 07 (features, years, LGD, calibration contest, policies and budgets); only the PD model changes.

| Family | Role | Why |
| --- | --- | --- |
| Logistic regression, ridge style (L2) | PD candidate | Built for yes/no outcomes; the long-standing credit-scoring standard |
| Logistic regression, lasso style (L1) | PD candidate | Can switch weak columns off completely |
| Gradient boosting (`HistGradientBoostingClassifier`) | PD candidate | Small trees built one after another, each correcting the previous ones; forced to follow five risk directions |
| KNN | Learning baseline, never eligible | Stores every training borrower; "similar borrowers defaulted" is not a reason a lender can give |
| Linear, ridge and lasso regression | LGD, for learning | LGD is a number; for PD they could predict below 0% or above 100% |

- **Preparation for linear models and KNN** (learned from training loans only): categories one-hot as for the trees; income, loan amount and revolving balance logged; every number's gaps filled with the training median plus a 0/1 "was missing" flag; everything scaled to mean 0 and standard deviation 1. 19 features become 38 columns. A blank `mths_since_last_delinq` usually means "never late", so its flag keeps that signal.
- **Logistic regression:** `C` {0.0001, 0.001, 0.01, 0.1, 1, 10} × ridge (`lbfgs`) or lasso (`liblinear`), no class weights. 0.0001 was added before any boosting result was seen, when ridge challenger's best `C` sat at the edge of the grid; 0.001 stayed best.
- **Gradient boosting:** `learning_rate` {0.05, 0.1} × `max_iter` {200, 400} × `max_leaf_nodes` {15, 31} × `min_samples_leaf` {200, 1000}. Early stopping is off, because it would hold out a random slice of the training years.
- **Risk directions** (`monotonic_cst`), fixed before tuning: a higher FICO score or income never raises risk; a higher debt-to-income ratio, more recent inquiries or a bigger loan for the income never lowers it.
- **KNN:** a random 50,000 training loans, application data only, k {25, 100, 400}.
- **LGD regression:** trained on the 20,622 defaulted training loans, judged by MAE on the 22,315 defaulted 2014 loans, predictions clipped to 0–1. Ridge `alpha` {1, 10, 100, 1000}; lasso `alpha` {0.0005, 0.001, 0.005, 0.01}. The PD contest keeps notebook 05's LGD.
- **The champion rule,** fixed in code before any new model was trained. For each pair:
  1. **Eligible:** the tree, the forest, the better logistic regression and gradient boosting. KNN never.
  2. **Rank** by 2014 ROC-AUC.
  3. **Prefer simple when close:** if the best logistic regression is within **0.005** of the top model, it is the champion.
  4. **One test on 2015:** the champion replaces the tree only if it passes notebook 07's three tests (ranking with the 95% paired-bootstrap interval above zero; higher return in at least 2 of 3 budgets; no worse than approving everyone).
- **Freeze:** every setting, calibration, cut-off and both champions were written to `models/more_models_frozen.json` before 2015 was scored.
- **Also measured:** file size and time to score one application; **wrong-way moves** (for 5,000 applicants from 2014, nudge one feature in the safer direction: FICO +20, income +25%, debt-to-income −5 points, one fewer inquiry, loan-to-income −0.05, and count how often the risk score goes **up**); and logistic reason codes, worth weight × (applicant's value − average applicant's value), counted only if they push the odds of default up by ×1.01 or more.

---

## Results

### Risk ranking

| Model | ROC-AUC 2014 | ROC-AUC 2015 | Avg precision 2014 | Avg precision 2015 |
| --- | --- | --- | --- | --- |
| Untuned depth-4 tree (notebook 02) | 0.615 | – | – | – |
| **PD tree v1** (application data, 177 leaves) | **0.630** | **0.627** | 0.199 | 0.212 |
| Challenger (+ interest rate, depth 6, 50 leaves) | 0.659 | 0.666 | 0.219 | 0.242 |
| LendingClub sub-grade (benchmark) | 0.660 | 0.679 | 0.216 | 0.251 |

Random guessing scores an average precision equal to the default rate (0.137 in 2014, 0.149 in 2015).

- **Ranking held up on the unseen year:** v1 lost only 0.003, and the challenger improved.
- **Adding the interest rate gained +0.029**, about twice what all the tuning gained. Once the tree knows LendingClub's price, the 19 application features add almost nothing beyond it (0.6593 vs 0.6596 in 2014).

### What drives risk

| Feature | Share of impurity reduction | ROC-AUC drop when shuffled (2014) |
| --- | --- | --- |
| FICO score | 38% | 0.053 |
| Annual income | 22% | 0.034 |
| Credit inquiries, last 6 months | 7% | 0.012 |
| Loan-to-income ratio | 6% | 0.009 |
| Debt-to-income ratio | 5% | 0.010 |

- **Permutation importance on unseen 2014 loans** confirms the impurity ranking. `pub_rec` and `delinq_2yrs` were never used.
- **The first two questions are FICO ≤ 709 and income ≤ about $61–66k.** Together they split training borrowers into four groups that default at **5.7%, 9.8%, 11.0% and 16.9%**. The riskiest group is also the largest (42% of borrowers).
- **Income can offset a lower score:** borrowers with FICO ≤ 709 but income above $65.6k default at 11.0%, close to high-FICO, lower-income borrowers (9.8%).

### Calibration

| | Average PD | Actual default rate | By decile |
| --- | --- | --- | --- |
| 2014 (July–December, out of sample) | 13.2% | 14.1% | 5.1% → 22.9% predicted vs 5.3% → 24.2% actual |
| 2015 (test) | 13.5% | 14.9% | 5.0% → 23.4% predicted vs 5.5% → 25.0% actual |

- **The order is always right:** the actual rate rises in every decile, and the riskiest tenth defaults **4.6×** as often as the safest (2015).
- **The level lags drift:** PDs calibrated on 2014 run about 1.4 points low on the riskier 2015 loans. The challenger, which reads risk partly from the rate, runs lower still (12.3%).

### Loss given default

| | Train 2010–13 | 2014 | 2015 |
| --- | --- | --- | --- |
| Defaulted loans | 20,622 | 22,315 | 42,089 |
| Average LGD | 52.4% | 50.7% | 52.1% |
| MAE: training average | – | 0.1875 | 0.1926 |
| MAE: LGD tree (depth 4, 15 leaves) | – | 0.1871 | 0.1923 |

- **LGD spans almost 0–100%** and depends mainly on **when** the borrower stops paying. Stopping after 12 payments still leaves about 71% of a 13% loan unpaid; stopping after 30 leaves about 20%. The application cannot show that timing.
- **The tree only matched the average.** Its first split, recent inquiries (0: 50.2% vs 1+: 54.1%), explains under 1% of the variance.
- **Default frequency drifted (12.4% → 13.7% → 14.9%), but loss severity did not (≈ 52%).**

### Approve or decline

**Every LendingClub grade was profitable in 2014:**

| Grades approved | Share of loans | Realised profit |
| --- | --- | --- |
| A | 21.7% | $38.4M |
| A–B | 54.6% | $103.4M |
| A–C | 81.7% | $152.4M |
| A–D | 94.3% | $172.9M |
| A–E | 98.7% | $178.8M |
| A–F | 99.9% | $180.3M |
| **A–G (everyone)** | 100% | **$180.5M** |

Each grade earned roughly $800–1,200 per loan. Lending only to grades A–C would have cost **$28M**.

**All four policies chose to approve everyone:**

| | 2014 | 2015 |
| --- | --- | --- |
| Realised profit (every policy) | $180.51M | $229.91M |
| Profit per loan | $1,110 | $813 (−27%) |
| Default rate | 13.73% | 14.88% |

Both tree curves rose all the way to 100% approval: every slice they would have declined still made money overall. At the same approval share, though, both trees earned more than the grade cut-offs.

**The naive rule and adverse selection (notebook 04).** "Approve if expected profit > 0" declined 1,909 loans (1.2%) that made **$1.30M** and defaulted at only **11.9%**, below the 13.7% average. Sorting 2014 loans into tenths by expected profit shows why:

| Group (by expected profit) | Average loan | Average rate | Predicted PD | Actual default rate | Realised profit per loan |
| --- | --- | --- | --- | --- | --- |
| 1 (lowest) | $6,606 | 10.6% | 18.2% | 12.1% | $459 |
| 5 | $9,965 | 12.4% | 13.6% | 14.0% | $798 |
| 10 (highest) | $26,817 | 14.9% | 11.7% | 15.9% | $2,826 |

- Expected profit is driven largely by **loan size**.
- **The PD tree was wrong exactly where it disagreed with LendingClub's pricing.** In group 1, low rates mean LendingClub judged the borrowers safe while the tree judged them risky; in group 10 it was the other way round. **LendingClub was closer to the truth both times.**

**Early repayment explains why expected profit was optimistic** ($1,306 expected vs $1,110 realised per loan in 2014). Repaid borrowers paid a median of 94% but an average of only **80%** of their scheduled interest, and 45% paid under 90%.

### Picking loans under a budget

**Realised return per dollar (%), over the loans' life:**

| Strategy | 2014: 25% | 50% | 75% | 2015: 25% | 50% | 75% |
| --- | --- | --- | --- | --- | --- | --- |
| Safest grades first | 7.56 | 8.54 | 8.89 | **6.80** | **7.02** | **6.95** |
| Highest interest rate first | 8.80 | 9.19 | 9.25 | 4.58 | 5.71 | 6.21 |
| PD tree v1 | 10.34 | 9.87 | 9.33 | 5.79 | 6.29 | 6.41 |
| **Challenger** | **10.44** | **10.07** | **9.37** | 6.64 | 6.64 | 6.60 |
| Random picking (market) | 8.82 | 8.82 | 8.82 | 6.35 | 6.35 | 6.35 |

**Extra profit vs random picking, 2015 ($ millions):**

| Strategy | 25% | 50% | 75% |
| --- | --- | --- | --- |
| Safest grades first | +4.08 | +12.05 | +16.40 |
| Highest interest rate first | −16.03 | −11.54 | −3.81 |
| PD tree v1 | −5.03 | −1.16 | +1.75 |
| **Challenger** | **+2.58** | **+5.17** | **+6.87** |

- **In 2014, both trees beat every simple rule.** They picked loans whose rate was high **relative to** their predicted risk, and their advantage was largest when money was tightest.
- **In 2015, the trade-off between rate and risk shifted.** Risky, high-rate loans no longer earned enough to cover their defaults: "highest rate first" became the worst strategy and "safest first" the best. PD tree v1, which leaned towards high-rate loans, fell below random at 25% and 50%.
- **Risk ranking stayed stable while profit did not,** so the reversal came from **pricing**, not from the risk model.
- **The challenger was the only strategy above random picking at every budget in both years.**

### Explanations

| Reasons per declined applicant | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- |
| Applicants (2015 demonstration, 14,148 declines) | 3 | 211 | 2,051 | 11,883 |

No policy declined anyone, so the 5% of 2015 applicants with the lowest expected return were treated as declined to demonstrate the method. All 14,148 received 1–4 reasons, and none was declined for pricing alone.

<details>
<summary>Most common reasons</summary>

| Feature | In the reasons of | As the main reason | Average rise in default rate |
| --- | --- | --- | --- |
| FICO score | 98.9% | 736 | 2.2 pts |
| Annual income | 90.1% | 1,041 | 2.3 pts |
| Loan-to-income ratio | 41.0% | **4,763** | 3.1 pts |
| Credit inquiries, last 6 months | 40.3% | 690 | 2.5 pts |
| Debt-to-income ratio | 31.9% | 2,916 | 3.1 pts |
| Home ownership | 20.7% | 78 | 2.0 pts |
| Revolving balance | 10.6% | 972 | 4.4 pts |
| Years in current job | 7.3% | 997 | 6.7 pts |
| Employment length not given | 1.4% | 193 | 7.1 pts |

The rises match the tree itself: FICO ≤ 709 moves the training default rate from 12.4% to 14.6% (+2.2), and income ≤ $65.6k then moves it to 16.9% (+2.3).

</details>

**Example: a real 2015 applicant**

| | |
| --- | --- |
| Loan | $9,600 at 13.33% for 36 months (sub-grade C3); $325 a month; $2,100 interest if repaid |
| Model | PD 26.6%, LGD 55.9% → expected loss ≈ $1,427, expected profit ≈ **$112** (1.2% of the loan) |
| Reasons | 1. Loan-to-income ratio above 0.27 (the loan is more than 27% of yearly income) · +3.0 pts<br/>2. Annual income of $41,749 or less · +2.4 pts<br/>3. One or more credit inquiries in the last 6 months · +2.4 pts<br/>4. FICO score of 684 or less · +2.3 pts |
| What happened | Defaulted after about 29 monthly payments' worth; realised profit **−$233** (actual LGD ≈ 23%) |

The model was right that this borrower was risky, but wrong about the cost: a late default leaves little unpaid, and nobody can see that timing on application day.

### Serving the tree (notebook 06)

Since notebook 09, the API and the demo serve Forest v1: see [Serving Forest v1](#serving-forest-v1-notebook-09). The results below are the tree's, from notebook 06.

**Same risk, different price, different decision.** Two applications scored by the API:

| | Typical applicant | Stretched applicant |
| --- | --- | --- |
| Loan | $12,000 at 12.5% | $20,000 at 7.0% |
| PD / LGD | 10.8% / 47.9% | 26.6% / 55.9% |
| Expected profit | **+$1,569** (13.1%) | **−$1,339** (−6.7%) |
| Risk band | 4 of 10 | 10 of 10 |
| Decision | **Approve** | **Refer**, with four reasons |

The stretched applicant has exactly the same PD and reasons as the $9,600 applicant above, who was approved at 13.33%. At a 26.6% PD the break-even rate is about 12.4%, so a 7% loan cannot cover the risk: the decision depends on risk **and** price together.

**How often the service would refer, and what those loans really did:**

| Year | Cut-off | Referred | Default rate: referred | Default rate: approved | Realised profit of referred loans |
| --- | --- | --- | --- | --- | --- |
| 2014 | 0% | 1.2% (1,909) | 11.9% | 13.8% | +$1.30M |
| 2014 | 4% | 8.8% (14,256) | 12.6% | 13.8% | +$11.16M |
| 2015 | 0% | 2.1% (5,904) | 12.7% | 14.9% | +$3.64M |
| 2015 | 4% | 13.9% (39,198) | 12.1% | 15.3% | +$27.62M |

Referred loans defaulted **less** than approved ones at every cut-off in both years and were profitable, so automatic declines would have thrown money away. A referral means "the model and the price disagree, take a second look", not "this borrower will default". At the default 0% cut-off about 2% of applicants are referred.

### Random forest vs decision tree

Method and rule: [section 13](#13-random-forest-challengers-notebook-07).

**Frozen choices (2014):**

| | Forest v1 | Forest challenger |
| --- | --- | --- |
| Columns each split may choose from | 5 of 35 (`sqrt`) | 6 of 36 (`sqrt`) |
| Smallest leaf | 50 loans (single tree: 250) | 50 loans |
| Class weights | none | `balanced_subsample` |
| Trees kept | 150 | 200 |
| Calibration | Platt | Platt |
| Approval cut-off | none: approve everyone | none: approve everyone |
| 2014 ROC-AUC (its tree) | 0.657 (0.630) | 0.675 (0.659) |

**2015, the one-time test:**

| | PD tree v1 | **Forest v1** | Challenger tree | **Forest challenger** | LendingClub sub-grade |
| --- | --- | --- | --- | --- | --- |
| ROC-AUC | 0.627 | **0.656** | 0.666 | **0.680** | 0.679 |
| Average precision | 0.2123 | **0.2355** | 0.2418 | **0.2580** | 0.2506 |
| Brier score | 0.1236 | **0.1221** | 0.1216 | **0.1207** | – |
| Return, 25% of dollars | 5.79% | **6.41%** | 6.64% | **7.31%** | – |
| Return, 50% of dollars | 6.29% | **6.66%** | 6.64% | **6.95%** | – |
| Return, 75% of dollars | 6.41% | **6.60%** | 6.60% | **6.71%** | – |
| Trees / leaves | 1 / 177 | 150 / 211,693 | 1 / 50 | 200 / 301,634 | – |
| Model file | 17 KB | 12.3 MB | 7 KB | 22.2 MB | – |
| Scoring one application | 23 ms | 51 ms | 24 ms | 54 ms | – |

Random picking returned 6.35% at every budget. Every approval policy approved everyone and earned $229.9M. Times are for the shared `score` function on a laptop.

**Forest minus tree on 2015, with 95% paired-bootstrap intervals:**

| Pair | ROC-AUC | Return, 25% | Return, 50% | Return, 75% |
| --- | --- | --- | --- | --- |
| Application data only | +0.029 (+0.027 to +0.031) | +0.62 pts (+0.47 to +0.77) | +0.38 (+0.31 to +0.45) | +0.18 (+0.15 to +0.22) |
| Plus interest rate | +0.014 (+0.013 to +0.015) | +0.68 pts (+0.50 to +0.83) | +0.31 (+0.23 to +0.40) | +0.11 (+0.07 to +0.17) |

**What the interval means.** The gap on 2015 could have been luck in which loans happened to be in the test set. To check, both frozen models were kept fixed, the 2015 loans were redrawn with replacement at the same size 200 times, and the gap was recorded each time. For Forest v1 the middle 95% of those 200 gaps ran from +0.027 to +0.031, all above zero, so its lead does not come from which loans were sampled. "Paired" means both models are scored on the same redrawn loans, so luck that affects both (loans that are hard for every model) cancels out. The interval does not cover change over time or the forest's own random seed.

**Verdict: both forests passed all three tests, so the random forest is better for this problem.** All eight intervals lie above zero.

- **The lead held on the unseen year.** Forest v1 beat the tree by 0.027 ROC-AUC on 2014 and by 0.029 on 2015, and it barely moved between years (0.657 → 0.656).
- **Better ranking turned into better picks.**
  - Each forest earned more than its tree at every budget, in both 2014 and 2015.
  - At the 25% budget in 2015 (about $0.9 billion of loans), that was about **$5.6M more** for Forest v1 and **$6.1M more** for Forest challenger.
  - Forest v1 stayed above random picking where PD tree v1 fell below it.
  - Forest challenger at 25% was the best strategy of all: **+$8.7M** against random picking.
- **The forest challenger matches LendingClub's own grade on 2015:** ROC-AUC 0.680 against 0.679, and average precision 0.258 against 0.251.
- **Sharper separation.** On 2015, the safest 10% of loans by Forest v1 defaulted at **4.2%** and the riskiest 10% at **27.6%**, against 5.5% and 25.0% for PD tree v1.
- **Why the forests win:**
  - Letting each split choose from only a few random columns won every comparison in tuning.
  - Averaging allowed leaves of 50 loans instead of 250.
  - Shuffling features shows the trees lean on a few inputs: FICO and income for v1, and the interest rate for the challenger tree (ROC-AUC drop 0.105). Once the challenger tree knows the rate, it all but ignores FICO.
  - The forests spread their weight across FICO, income, debt-to-income, loan-to-income and credit-history details.
- **What the forests did not fix:**
  - In 2015, "safest grades first" still beat every model at the 50% and 75% budgets (7.02% and 6.95%).
  - All four models under-predicted the 2015 default rate (14.9%), by 1.4–2.6 points.
  - So recalibrating on recent loans matters as much as the choice of algorithm.
- **The price is explanations, more than speed.**
  - Forest v1's file is about 700 times bigger than the tree's, but it still scores an application in about 50 ms.
  - Its reasons are net effects averaged over 150 trees ("FICO score of 667, +4.0 points"), not one checkable rule ("FICO score of 709 or lower").
  - Both models gave every one of the 14,140 demonstration declines 1–4 reasons, but they named the same main reason for only **26.8%** of them.
  - The forest always fills all four places, so it needs a minimum-effect threshold before serving.
  - Its main reasons were FICO (46% of declines), income (21%), loan-to-income (16%) and debt-to-income (7%).

> The trees' 2015 results were already known from notebook 05 when the forests were built. No forest choice used 2015, but 2015 has now been looked at twice. (Notebook 09 later put Forest v1 behind the live API and demo.)

### Which model for real-time scoring?

Method and rule: [section 14](#14-more-model-families-notebook-08).

**Chosen on 2014 and frozen:**

| Model | Setting chosen on 2014 | Calibration | 2014 ROC-AUC |
| --- | --- | --- | --- |
| Logistic ridge v1 | `C` = 0.01 | Platt | 0.6514 |
| Logistic lasso v1 | `C` = 0.1 (4 of 38 columns switched off) | isotonic | 0.6513 |
| **Boosting v1** | learning rate 0.05, 200 trees, up to 31 leaves, at least 1,000 loans per leaf | isotonic | **0.6594** |
| KNN v1 | k = 400 on 50,000 stored loans | Platt | 0.6415 |
| Logistic ridge challenger | `C` = 0.001 | isotonic | 0.6717 |
| **Logistic lasso challenger** | `C` = 0.01 (16 of 39 columns switched off) | isotonic | **0.6718** |
| Boosting challenger | learning rate 0.05, 400 trees, up to 15 leaves, at least 1,000 loans per leaf | Platt | 0.6758 |

Every approval cut-off was again "approve everyone".

**The champions (2014 ROC-AUC):**

| Pair | Tree | Forest | Best logistic | Boosting | Logistic's gap to the top | Champion |
| --- | --- | --- | --- | --- | --- | --- |
| Application data only | 0.6301 | 0.6566 | 0.6514 (ridge) | **0.6594** | 0.0080 | **Boosting v1** (highest ROC-AUC) |
| Plus interest rate | 0.6593 | 0.6750 | **0.6718** (lasso) | 0.6758 | 0.0040 | **Logistic lasso challenger** (within 0.005 of the top) |

**2015, application data only (the live candidates):**

| | PD tree v1 | Forest v1 | Logistic ridge v1 | Logistic lasso v1 | **Boosting v1** | KNN v1 |
| --- | --- | --- | --- | --- | --- | --- |
| ROC-AUC | 0.6269 | 0.6561 | 0.6529 | 0.6528 | **0.6605** | 0.6403 |
| Average precision | 0.2123 | 0.2355 | 0.2332 | 0.2329 | **0.2396** | 0.2216 |
| Brier score (lower is better) | 0.1236 | 0.1221 | 0.1224 | 0.1223 | **0.1218** | 0.1230 |
| Return, 25% of dollars | 5.79% | 6.41% | 6.11% | 6.15% | **6.76%** | 6.03% |
| Return, 50% of dollars | 6.29% | 6.66% | 6.52% | 6.49% | **6.82%** | 6.43% |
| Return, 75% of dollars | 6.41% | 6.60% | 6.54% | 6.53% | **6.68%** | 6.48% |
| Model file | 0.017 MB | 12.5 MB | 0.003 MB | 0.003 MB | 0.29 MB | 3.3 MB |
| Scoring one application | 35 ms | 41 ms | 30 ms | 22 ms | 58 ms | 58 ms |
| Wrong-way moves, FICO +20 | 13.3% | 4.1% | **0%** | **0%** | **0%** | 10.1% |
| **Decline reasons with existing code** | Yes | **Yes** | Yes | Yes | **No** | No |

Random picking returned 6.35% at every budget, and every approval policy approved everyone ($229.9M). Times are one application through the shared `score` function on a laptop and vary by 20–30 ms between runs (notebook 07 measured 23 ms for the tree).

**2015, plus interest rate (the investor's view, for information):**

| | Challenger tree | Forest challenger | Logistic ridge | **Logistic lasso** | Boosting | LendingClub sub-grade |
| --- | --- | --- | --- | --- | --- | --- |
| ROC-AUC | 0.6656 | 0.6797 | 0.6790 | 0.6792 | **0.6808** | 0.6786 |
| Average precision | 0.2418 | 0.2580 | 0.2564 | 0.2563 | **0.2584** | 0.2506 |
| Brier score | 0.1216 | 0.1207 | 0.1209 | 0.1209 | **0.1206** | – |
| Return, 25% / 50% / 75% | 6.64 / 6.64 / 6.60% | 7.31 / 6.95 / 6.71% | 6.80 / 6.77 / 6.62% | 6.84 / 6.77 / 6.63% | **7.36 / 7.14 / 6.87%** | – |
| Model file | 0.007 MB | 22.3 MB | 0.003 MB | 0.003 MB | 0.28 MB | – |
| Wrong-way moves, FICO +20 | 0.1% | 16.7% | 0% | 0% | 0% | – |

**Champion minus tree on 2015, with 95% paired-bootstrap intervals:**

| Pair | ROC-AUC | Return, 25% | Return, 50% | Return, 75% |
| --- | --- | --- | --- | --- |
| Boosting v1 − PD tree v1 | +0.0336 (+0.0315 to +0.0351) | +0.97 pts (+0.80 to +1.14) | +0.53 (+0.44 to +0.62) | +0.27 (+0.22 to +0.32) |
| Logistic lasso − challenger tree | +0.0136 (+0.0125 to +0.0150) | +0.21 pts (+0.003 to +0.40) | +0.13 (+0.04 to +0.22) | +0.03 (−0.02 to +0.09) |

**Verdict: both champions passed all three tests.** Gradient boosting is the most accurate application-data model, and the investor pair's champion is lasso-style logistic regression. Seven of the eight intervals lie above zero; the investor champion's gain at the 75% budget could be luck.

- **The 2014 order held exactly on 2015:** boosting, forest, logistic regression, KNN, tree. No application-data model moved by more than 0.0032 ROC-AUC between the years.
- **Boosting v1 against PD tree v1** earned about **$8.8M** more at the 25% budget (about $0.9 billion of loans), **$9.6M** more at 50% and **$7.3M** more at 75%. Boosting and Forest v1 were the only application-data models above random picking at 25%; the tree, both logistic models and KNN fell below it.
- **A 3 KB model came close to a 12 MB one.** Logistic ridge v1 scored 0.6529 against Forest v1's 0.6561, and its 38 weights read like a scorecard: one standard deviation more FICO multiplies the odds of default by 0.66, and a small-business loan carries about 2.6 times the odds of a credit-card refinancing loan, everything else equal. Lasso showed that about 16 of the 38 columns add almost nothing.
- **Wrong-way moves.** Boosting (forced by its risk directions) and logistic regression (one weight sign for everyone) never raised anyone's risk after a safer change. PD tree v1 raised the risk of **13.3%** of applicants whose FICO score rose by 20 points, Forest v1 4.1% and KNN 10.1%. The income and loan-to-income nudges change one column and leave the other, which creates combinations the flexible models never saw; FICO and inquiries are the clean tests.
- **LendingClub pulled ahead in 2015.** Its sub-grade was level with Boosting v1 on 2014 (0.6596 against 0.6594) but well ahead on 2015 (0.6786 against 0.6605), and "safest grades first" beat Boosting v1 at the 50% and 75% budgets (7.02% and 6.95% against 6.82% and 6.68%). With the interest rate as an input, every model except the tree matched or beat the grade.
- **The investor champion won on simplicity, not money.** Logistic lasso beat its tree, but boosting with the interest rate earned more at every budget, and "safest grades first" earned more at 50% and 75%.
- **Probabilities drifted for every model.** Application-data models predicted an average of 13.4–13.6% against 14.9% actual on 2015; with the interest rate, 12.3–12.8%. Boosting v1 had the best Brier score (0.1218).
- **KNN:** a larger k was better (2014 ROC-AUC 0.5942 at k = 25, 0.6415 at k = 400): with about 12% of training loans defaulting, 25 neighbours hold only about 3 defaults. It scored all 162,570 loans of 2014 in about 30 seconds, so its weakness for live use is that it carries the stored borrowers and has no specific reasons, not speed.
- **LGD:** linear, ridge and lasso regression all reached an MAE of 0.1857 on 2014 defaults, against 0.1871 for the LGD tree and 0.1875 for the average: 0.19 points better, about $19 on a $10,000 defaulted loan. The penalties made no difference.
- **Logistic reasons:** logistic ridge v1 and PD tree v1 gave 1–4 reasons to all 14,140 demonstration declines and named the same main reason for 22.8% of them. Logistic reasons quote the applicant's own value with an odds multiplier ("FICO score of 667, odds of default ×1.57") and take about 2 ms. Some are statistically real but indefensible as stated, such as "no delinquency on record (×1.08)", so reasons need screening before they are shown to applicants.

**Which model goes live.** Gradient boosting was the most accurate model, but it cannot give decline reasons without an extra method (such as SHAP values). Explanations are required, so the API and the demo now serve **Forest v1** (notebook 09), the most accurate model that explains itself. This costs about 0.004 ROC-AUC and $2.3–3.2M per budget on 2015 compared with boosting, while still beating PD tree v1 by 0.029 ROC-AUC and $5.0–6.8M per budget. Switching to boosting is the next step once it can explain its decisions.

| 2015 | Boosting v1 | **Forest v1 (served)** | PD tree v1 (served before) |
| --- | --- | --- | --- |
| ROC-AUC | 0.6605 | 0.6561 | 0.6269 |
| Extra profit vs random: 25% / 50% / 75% budget | +$3.7M / +$8.5M / +$9.1M | +$0.6M / +$5.7M / +$6.8M | −$5.0M / −$1.2M / +$1.8M |
| Wrong-way moves, FICO +20 | 0% | 4.1% | 13.3% |
| Decline reasons with existing code | No | Yes | Yes |

The forest keeps about 87% of boosting's ranking gain over the tree (0.029 of 0.034). This is not a choice made by looking at 2015: the forest's win came from notebook 07's frozen test, and boosting is held back by a requirement (explanations), not by a score.

> 2015 has now been looked at three times (notebooks 05, 07 and 08). Every notebook 08 choice was made on 2014 and frozen first, but each new contest was designed knowing the earlier 2015 results. Notebook 09 then switched the live API and demo to Forest v1.


### Serving Forest v1 (notebook 09)

Method: [section 12](#12-serving). Nothing was retrained; the served forest is the frozen one from notebook 07.

| Check | Result |
| --- | --- |
| Same forest as notebook 07 | 2015 ROC-AUC 0.6561, average precision 0.2355, Brier 0.1221: identical |
| Training-serving skew | All 282,787 loans from 2015: zero difference in PD, LGD and expected profit |
| Saved bundle | 14.4 MB; reloads in 0.4 s; identical decisions for 200 applications after reloading |
| Risk bands (2014) | Exactly 10% of loans each; the actual default rate rises in every band, from 3.9% (band 1) to 26.5% (band 10) |
| Hosted demo | scikit-learn 1.9.0 in the notebook and 1.9.1 pinned for the hosted demo: the same 1.9 release |

**Reasons with the 0.5-point minimum** (14,140 demonstration declines, 2015):

| Reasons per applicant | 0 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- |
| No minimum (notebook 07) | 0 | 0 | 0 | 0 | 14,140 |
| At least 0.5 points (served) | 0 | 6 | 149 | 909 | 13,076 |

The minimum trimmed small trailing reasons for 1,064 applicants (7.5%) and left nobody without a reason. Main reasons: FICO score (46.3%), annual income (21.4%), loan-to-income ratio (16.4%), debt-to-income ratio (7.2%), recent credit inquiries (5.2%) and credit card utilisation (1.8%), the same picture as notebook 07.

**Three applications, scored by both serving bundles:**

| | Typical: $12,000 at 12.5% | Stretched: $20,000 at 7.0% | A real 2015 applicant: $9,600 at 13.33% (defaulted) |
| --- | --- | --- | --- |
| Forest v1 (served) | Approve · PD 7.8% · band 2 · no reasons | Refer · PD 37.5% · band 10 · four reasons | **Refer** · PD 32.0% · expected return −3.0% |
| PD tree v1 | Approve · PD 10.8% · band 4 · two reasons | Refer · PD 26.6% · band 10 · four reasons | Approve · PD 26.6% · expected return +1.2% |

- **The typical applicant sits just below two of the tree's cut-offs** (income $65,000 against $65,634, FICO 700 against 709), and the tree counts each fully against them (+2.2 points each). Averaged over 150 trees with different cut-offs, values this close to typical barely move the forest, and no feature adds 0.5 points.
- **The forest quotes the applicant's own numbers** ("loan amount is 62% of annual income", "FICO score of 665", "3 credit inquiries in the last 6 months") where the tree quotes its cut-offs ("more than 27%", "684 or lower", "1 or more").
- **The real $9,600 applicant**, who defaulted and lost $233, was approved by the tree but referred by the forest: FICO 662, a loan of 34% of a $28,000 income and a debt-to-income ratio of 31.9%.
- **Speed:** about 0.2 seconds per decision with reasons on a laptop, against about 0.05 seconds for the tree. Most of the time goes on the reasons, which follow the applicant through all 150 trees.

---

## Scorecard against the project brief

| Success measure | Target | Result | Verdict |
| --- | --- | --- | --- |
| Realised profit (main) | A tree policy earns more than approve-everyone and the grade policy on 2015 | All four policies approved everyone: $229.9M each | ❌ Not met (tie) |
| Risk ranking | ROC-AUC and average precision on 2015, reported next to the sub-grade (0.679) | v1 0.627 / 0.212; challenger 0.666 / 0.242; forest challenger 0.680 / 0.258 (notebook 07); boosting v1 0.6605 / 0.2396, the best on application data alone (notebook 08) | ⚠️ Application-data models below the benchmark; ✅ the forest and boosting challengers match it |
| Calibration | Predicted PD lines up with the actual rate in each segment | 2014: within about 2 pts per decile. 2015: about 1.4 pts low in every decile | ⚠️ Partly met |
| Loss prediction | LGD MAE on 2015 below the average | 0.1923 vs 0.1926 | ✅ Met, by a negligible margin |
| Stability | No large drop from 2014 to 2015 | Ranking stable (0.630 → 0.627; Forest v1 0.657 → 0.656; Boosting v1 0.6594 → 0.6605); the trees' budget advantage not stable, but both forests and Boosting v1 stayed above random picking at every budget | ⚠️ Partly met |
| Explainability | Every decline has 1–4 reasons | Tree: 14,148 of 14,148. Served Forest v1, with the 0.5-point minimum: 14,140 of 14,140 | ✅ Met |
| No leakage | Zero post-issue inputs, checked automatically | Check passes for both models | ✅ Met |

The headline profit target was not met, and the reason is the project's most useful finding: **on loans that LendingClub had already approved and priced, no rule built from these features could find borrowers worth rejecting, and an advantage at picking loans in one year did not survive a change in pricing the next.** Notebook 07 softens the second half. Both random forests stayed above random picking at every budget in both years, although in 2015 "safest grades first" still beat every model at the 50% and 75% budgets. Notebook 08 found a more accurate model, gradient boosting, but the same pattern held: on application data alone it fell behind LendingClub's own grade in 2015.

---

## Lessons

1. **Ranking risk is not the same as making money.** The trees kept ranking risk on the unseen year, but profit depended on whether interest rates covered that risk.
2. **Adverse selection is real.** A weaker model second-guessing a stronger pricer collects its own mistakes: the loans it disliked most were the ones LendingClub had priced correctly.
3. **Safe is not the same as profitable.** In 2014 every grade made money, and "safest grades first" was the worst way to invest a limited budget.
4. **Out-of-time testing with frozen choices exposes drift that random splits hide.** The 2014 winner did not survive 2015, and the frozen file proves nothing was adjusted afterwards.
5. **Drift was in how often loans defaulted, not how much each default cost.** The default rate rose every year, while LGD stayed at about 52%.
6. **Early repayment matters.** Repaid borrowers paid on average only 80% of the scheduled interest.
7. **Outcome lag makes calibration hard.** A 36-month loan's outcome is known only three years later, so production models need early-warning signals (such as recent delinquencies) to stay calibrated.
8. **Averaging many trees beat one carefully tuned tree, and the gain held on the unseen year.** Letting each split see only a few random columns made the forests use affordability and credit-history signals that the single trees ignored.
9. **Explanations belong to the model, not the applicant.** The tree and the forest named the same main reason for only 27% of the same declined applicants, so switching models changes what customers are told.
10. **Requirements first, then accuracy.** The most accurate model, gradient boosting, cannot go live until it can explain its decisions; the forest is the most accurate model that can. Knowing the price (about 0.004 ROC-AUC and $2.3–3.2M per budget on 2015) turns that into a decision rather than a compromise.
11. **Constraints that match common sense cost nothing here.** Gradient boosting forced to follow five risk directions was still the most accurate model, while the unconstrained tree raised the risk of 13.3% of applicants whose FICO score improved.
12. **A simple model gets most of the way.** A 3 KB logistic regression ranked only 0.0032 behind a 12 MB forest on 2015, never moved a score the wrong way, and its weights read like a credit scorecard.
13. **Beating a benchmark once says little about the next year.** On application data alone, the best model matched LendingClub's sub-grade on 2014 and fell 0.018 behind it on 2015.
14. **Serving is a test of its own.** Before Forest v1 went live it had to reproduce notebook 07's results, score every 2015 loan identically through the API's route, and give identical decisions after being saved and reloaded. The one problem that reached the live demo, an old copy of the shared module still in memory after the push, came from the hosting and was fixed by a reboot.

---

## Limitations

- **Accepted loans only.** Rejected applicants are not in the data (no reject inference), so the approve/decline conclusions apply to LendingClub's already-approved population.
- **Narrow scope.** Only 36-month loans issued 2010–2015 are covered; 60-month loans and later years are not.
- **Simplified expected profit.** It ignores early repayment, servicing fees, funding costs and the time value of money. Realised profit is not discounted.
- **The most accurate model is not served.** The API and the demo serve Forest v1. Gradient boosting, the most accurate model, has no reason codes yet and needs an extra method (such as SHAP values) first.
- **Forest reasons are averages.** Each forest reason is a feature's net effect averaged over 150 trees, not one rule an applicant can check, and working them out takes most of the 0.2 seconds a decision needs.
- **A home advantage on 2014.** Calibration, cut-offs and every model setting were chosen on 2014, so 2014 results are slightly optimistic; 2015 is the honest test.
- **2015 used three times.** The trees were tested on 2015 in notebook 05, the forests in notebook 07 and the other model families in notebook 08. Every choice was made on 2014 and frozen before 2015 was scored, but each new contest was designed after the earlier 2015 results were known.
- **Reason codes in demonstration mode.** No policy declined anyone, so reasons were shown for the 5% lowest expected return, for the trees, the forests and logistic regression.
- **A simple wrong-way check.** It changes one feature at a time, so the income and loan-to-income nudges create applicants whose numbers do not quite add up. It counts how often a risk score rises, not by how much.
- **Accountability check not done yet.** `addr_state` is kept out of the inputs, but results have not yet been compared across states.
- **A demonstration service.** The Streamlit demo is on a free tier that sleeps after 12 hours without visitors. The API runs locally and has no authentication or rate limits. Both show how the model would be served, not a production deployment.

---

## Next steps

- **A prepayment model:** a third tree predicting the share of scheduled interest a borrower will actually pay, to make expected profit realistic.
- **Drift monitoring and recalibration** using early-delinquency signals instead of waiting three years for outcomes.
- **Serve gradient boosting** once it can explain its decisions (SHAP values, or "what-if" reasons that swap one of the applicant's values for the average applicant's and measure how much the risk drops).
- **Risk-based pricing:** show each applicant's break-even interest rate, the lowest rate at which expected profit is zero, using the model's own PD and LGD instead of LendingClub's rate.
- **Fairness and accountability:** compare approval and error rates across states.
- **Faster forest reasons:** build each tree's table of split effects once, when the bundle is saved, instead of rebuilding it for every application.
- **Engineering:** automated tests for the API (pytest with FastAPI's `TestClient`), pinned versions for the whole project (the hosted demo's are already pinned), experiment tracking with MLflow, and a Docker image so the API can be hosted too.

---

## Repository structure

```
lendingclub-credit-risk/
├── data/                                    # not in git
│   ├── raw/accepted_2007_to_2018Q4.csv.gz   # Kaggle download (374 MB)
│   └── interim/
│       ├── loans_36m_2010_2015.parquet      # notebook 01: 612,055 × 42
│       ├── loans_prepared.parquet           # notebook 02: + engineered features and split labels (612,055 × 48)
│       └── valid_2014_scored.parquet        # notebook 04: PD, LGD, expected and realised profit for every 2014 loan
├── notebooks/
│   ├── 01_load_and_filter.ipynb
│   ├── 02_leakage_audit_and_eda.ipynb
│   ├── 03_features_and_pd_tree.ipynb
│   ├── 04_calibration_lgd_and_profit.ipynb
│   ├── 05_policies_test_and_reasons.ipynb
│   ├── 06_serving_api_and_demo.ipynb
│   ├── 07_random_forest_vs_tree.ipynb
│   ├── 08_more_model_families.ipynb
│   └── 09_serve_forest_v1.ipynb
├── src/
│   └── credit_risk.py                       # shared scoring, calibration, profit, serving, reason-code, forest, linear, boosting and KNN code
├── app/
│   ├── api.py                               # FastAPI service: GET /, POST /score, GET /health, /docs
│   ├── schemas.py                           # what the API accepts and returns (pydantic)
│   ├── demo.py                              # Streamlit demo page: Forest v1, with a switch to the tree (hosted on Streamlit Community Cloud)
│   ├── requirements.txt                     # pinned versions the hosted demo installs
│   └── example_application.json             # notebook 06: a ready-made request
├── docs/                                    # screenshots used in this README
├── models/                                  # not in git except the two serving bundles; recreated by the notebooks
│   ├── pd_tree_v1.joblib, pd_tree_v1.json                # notebook 03
│   ├── credit_models_v1.joblib, credit_models_v1.json    # notebook 04: PD tree + isotonic calibrator + LGD tree
│   ├── credit_models_v2_challenger.joblib                # notebook 05
│   ├── policies_frozen.json                              # notebook 05: every 2014 choice, written before the 2015 test
│   ├── final_results.json                                # notebook 05: all 2015 results
│   ├── serving_bundle_v1.joblib                          # notebook 06: the tree's serving bundle (in git, 0.1 MB)
│   ├── forest_frozen.json                                # notebook 07: forest choices and the decision rule, written before the 2015 test
│   ├── forest_results.json                               # notebook 07: 2015 results, bootstrap intervals and verdict
│   ├── credit_models_v3_forests.joblib                   # notebook 07: both forests with their calibrators (about 35 MB)
│   ├── more_models_frozen.json                           # notebook 08: every choice and both champions, written before the 2015 test
│   ├── more_models_results.json                          # notebook 08: 2015 results, bootstrap intervals, costs and verdict
│   ├── credit_models_v4_more_families.joblib             # notebook 08: logistic, boosting and KNN models with their calibrators
│   └── serving_bundle_forest_v1.joblib                   # notebook 09: the served Forest v1 bundle (in git, 14.4 MB)
├── requirements.txt
└── README.md
```

---

## How to run

To just try it, open the [live demo](https://lendingclub-credit-risk-f8yhg4ertqeeuaxkzzuqh3.streamlit.app); no setup needed. To reproduce everything:

```bash
git clone https://github.com/rssurya08-web/lendingclub-credit-risk.git
cd lendingclub-credit-risk
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows PowerShell (cmd: .venv\Scripts\activate; macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
jupyter lab
```

If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

1. Download `accepted_2007_to_2018Q4.csv.gz` from Kaggle into `data/raw/`.
2. Run the notebooks **in order, 01 to 09**. Each one saves the files the next one reads.
3. Expect a few minutes for the slowest steps: reading the raw file in notebook 01, tuning 160 trees in notebook 03, and tuning 48 challenger trees in notebook 05. Notebook 07's forest search takes about 15–30 minutes, notebook 08 about 20 minutes (mostly the 24 logistic fits and 32 boosting fits), and notebook 09 about 5 minutes.
4. Start the API and the demo from the project folder, each in its own terminal with the virtual environment active:

```bash
uvicorn app.api:app --reload      # http://127.0.0.1:8000 (home page) and http://127.0.0.1:8000/docs
streamlit run app/demo.py         # http://localhost:8501
```

To call the API from PowerShell: `Invoke-RestMethod -Uri http://127.0.0.1:8000/score -Method Post -ContentType "application/json" -InFile app\example_application.json`

### Reproducibility

- Every tree uses `random_state=0`, and the budget tie-breaks use seed 0. A clean "Restart Kernel and Run All" reproduced every number in this README.
- Notebook 05 re-scores 2014 with the shared module and checks that the profit totals match notebook 04 to the dollar.
- Notebook 06 checks that the API's input route reproduces the tested scores for all 282,787 test loans.
- Notebook 07 checks that the saved trees reproduce notebook 05's ROC-AUC and budget returns before any comparison. The forests use `random_state=0`, and the bootstrap uses seed 0.
- Notebook 08 checks that the saved trees and forests reproduce the 2014 ROC-AUC saved by notebooks 05 and 07, and that the tree rows of its budget tables match notebook 05, before anything new is judged. Logistic regression and gradient boosting use `random_state=0`, the KNN sample seed 0 and the bootstrap seed 0.
- Notebook 09 checks that the forest reproduces notebook 07's 2015 ROC-AUC, average precision and Brier score, repeats the skew check on all 2015 loans, and reloads the saved bundle to confirm identical decisions before it is served.
- Saved `.joblib` models must be loaded with the same scikit-learn version that created them. The hosted demo pins its versions in `app/requirements.txt`; pinning the full project is on the next-steps list.

---

## Tech stack

Python · pandas · NumPy · scikit-learn (`Pipeline`, `ColumnTransformer`, `OneHotEncoder`, `DecisionTreeClassifier`, `DecisionTreeRegressor`, `RandomForestClassifier`, `HistGradientBoostingClassifier`, `LogisticRegression`, `KNeighborsClassifier`, `LinearRegression`, `Ridge`, `Lasso`, `SimpleImputer`, `StandardScaler`, `IsotonicRegression`, permutation importance) · matplotlib · joblib · pyarrow · FastAPI · pydantic · uvicorn · Streamlit · Streamlit Community Cloud · JupyterLab · Git/GitHub

**Skills demonstrated:** leakage auditing · out-of-time validation · hyperparameter tuning on a later-year fold · probability calibration · regression trees for loss severity · credit-risk economics (PD, LGD, expected loss, realised profit) · policy evaluation in dollars · pre-registered testing · ensemble methods (random forests, gradient boosting with monotonic constraints) · regularised logistic regression (L1 and L2) · KNN · regularised linear regression · model selection under business requirements (explainability, size, speed, sensible behaviour) · model comparison with paired-bootstrap confidence intervals · drift analysis · explainable decisions with reason codes · shared, reusable scoring code · model serving with an API and a hosted demo · training-serving skew testing

# LendingClub Credit-Risk Decisioning with Decision Trees

An end-to-end, explainable credit-risk system. At application time it predicts how likely a borrower is to default and how much would be lost, then approves or declines the loan with stated reasons.

## Problem

An online lender has to decide, when someone applies, whether to approve an unsecured personal loan. A loan that defaults loses most of its unpaid balance, and a good applicant who is wrongly declined costs the lender its interest income.

This project estimates each applicant's **probability of default (PD)** and **loss given default (LGD)**, using only information available at application time. It then chooses the approval cut-off that maximises realised profit on loans the model has never seen.

## Approach

- **Classification tree** (`DecisionTreeClassifier`) predicts PD. Each leaf is a risk segment.
- **Regression tree** (`DecisionTreeRegressor`) predicts LGD, trained on charged-off loans.
- **Expected profit** ≈ (1 − PD) × interest income − PD × LGD × loan amount.
- **Approval cut-off** is chosen on 2014 loans by realised profit, then tested once on 2015 loans.
- **Reasons**: each declined applicant gets up to four reasons, taken from their path down the tree.
- **Benchmarks**: approve everyone, and approve by LendingClub's own grade.

## Data

Source: [All Lending Club loan data](https://www.kaggle.com/datasets/wordsforthewise/lending-club) on Kaggle, file `accepted_2007_to_2018Q4.csv.gz`. The data is not stored in this repository: download it and place it in `data/raw/`.

Version 1 uses 36-month loans issued 2010–2015 that reached a final outcome: **612,055 loans, 13.9% of which defaulted**.

| Split | Issue years | Loans | Default rate |
| --- | --- | --- | --- |
| Train | 2010–2013 | 166,459 | 12.4% |
| Validation | 2014 | 162,570 | 13.7% |
| Test | 2015 | 283,026 | 14.9% |

Excluded on purpose:

- loans still running (no known outcome yet)
- 690 loans from 2010 marked "Does not meet the credit policy", which were issued under an older policy
- every column recorded after a loan was issued, such as payments received, which would leak the outcome

## Project status

- [x] Problem statement and plan
- [x] 01 · Load and filter the data
- [x] 02 · Leakage audit and EDA
- [x] 03 · Features and tuned PD tree
- [x] 04 · Calibration, LGD and expected profit
- [ ] 05 · Approval cut-off and reason codes
- [ ] 06 · API and demo app

## Repository structure

```
lendingclub-credit-risk/
├── data/              # not in git: raw/ holds the Kaggle file, interim/ the filtered data
├── notebooks/         # analysis notebooks, run in order
├── src/               # reusable code
├── models/            # saved models (not in git)
├── requirements.txt
└── README.md
```

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
jupyter lab
```

Then open the `notebooks/` folder and run the notebooks in order.

## Results so far (2014 validation loans)

| Step | Result |
| --- | --- |
| PD decision tree (depth 10, 177 leaves) | ROC-AUC 0.630, vs 0.615 for an untuned tree and 0.660 for LendingClub's sub-grade |
| Calibration (isotonic) | Raw scores averaged 48%; calibrated PDs are within about 2 points of the actual default rate in every risk decile (tested on Jul–Dec 2014) |
| LGD regression tree | MAE 0.1871 vs 0.1875 for the average: losses depend mostly on when borrowers stop paying, which the application does not show |
| "Approve if expected profit > 0" | $179.2M realised profit vs $180.5M for approving everyone: the 1,909 declined loans were safer than average (adverse selection against LendingClub's pricing) |

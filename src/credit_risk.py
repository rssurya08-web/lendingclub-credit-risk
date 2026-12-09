"""Shared code for the LendingClub credit-risk project.

Notebook 05 onwards and the API import this file, so every step that scores a loan
is written once. Everything here uses only what is known on the application day,
except realised_profit, which judges decisions afterwards.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

CATEGORICAL = ["purpose", "home_ownership", "verification_status"]

# Columns recorded after a loan is issued: never allowed as model inputs
POST_ISSUE = ["funded_amnt", "total_pymnt", "total_rec_prncp", "total_rec_int", "total_rec_late_fee",
              "recoveries", "collection_recovery_fee", "last_pymnt_amnt", "last_fico_range_high",
              "last_fico_range_low", "loan_status", "default"]


# ---------------------------------------------------------------- data
def split_loans(loans):
    """Apply the notebook 03 decisions; return train (2010-13), valid (2014) and test (2015)."""
    loans = loans[loans["application_type"] == "Individual"].copy()
    loans["emp_length_missing"] = loans["emp_years"].isna().astype(int)
    return tuple(loans[loans["split"] == name].copy() for name in ("train", "valid", "test"))


def subgrade_rank(sub_grade):
    """LendingClub's own risk order, A1 = 5 ... G5 = 34. Used only as a benchmark."""
    s = sub_grade.astype(str)
    return s.str[0].map("ABCDEFG".index) * 5 + s.str[1].astype(int)


# ---------------------------------------------------------------- PD model
def make_pd_model(features, min_frequency=1000, **tree_params):
    """One-hot encode the categories, pass numbers through, then a classification tree."""
    categorical = [c for c in features if c in CATEGORICAL]
    numeric = [c for c in features if c not in CATEGORICAL]
    prep = ColumnTransformer(
        [("categories", OneHotEncoder(min_frequency=min_frequency, handle_unknown="infrequent_if_exist",
                                      sparse_output=False), categorical),
         ("numbers", "passthrough", numeric)],
        verbose_feature_names_out=False,
    )
    return Pipeline([("prep", prep), ("tree", DecisionTreeClassifier(random_state=0, **tree_params))])


# ---------------------------------------------------------------- calibration
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def fit_calibrator(method, scores, y, base_rate=None):
    """Learn how to turn tree scores into real probabilities (see notebook 04)."""
    scores, y = np.asarray(scores), np.asarray(y)
    if method == "undo weights":
        return {"method": method, "shift": float(logit(base_rate))}
    if method == "Platt":
        return {"method": method, "model": LogisticRegression(C=1e6).fit(logit(scores).reshape(-1, 1), y)}
    if method == "isotonic":
        return {"method": method,
                "model": IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(scores, y)}
    raise ValueError(method)


def apply_calibrator(calibrator, scores):
    scores = np.asarray(scores)
    if calibrator["method"] == "undo weights":
        pd_ = sigmoid(logit(scores) + calibrator["shift"])
    elif calibrator["method"] == "Platt":
        pd_ = calibrator["model"].predict_proba(logit(scores).reshape(-1, 1))[:, 1]
    else:
        pd_ = calibrator["model"].predict(scores)
    return np.clip(pd_, 1e-4, 1 - 1e-4)


# ---------------------------------------------------------------- money
def interest_if_repaid(amount, annual_rate_pct, months=36):
    """Total interest over the full term, and the monthly payment (standard loan formula)."""
    r = np.asarray(annual_rate_pct) / 100 / 12
    payment = np.asarray(amount) * r / (1 - (1 + r) ** -months)
    return payment * months - np.asarray(amount), payment


def realised_profit(df):
    """What a loan actually earned or lost, from the payment records (judging only)."""
    return (df["total_rec_prncp"] + df["total_rec_int"] + df["total_rec_late_fee"]
            + df["recoveries"] - df["collection_recovery_fee"] - df["funded_amnt"])


def loss_given_default(df):
    """Share of the loan finally lost, for loans that defaulted (judging only)."""
    lost = df["funded_amnt"] - df["total_rec_prncp"] - df["recoveries"] + df["collection_recovery_fee"]
    return (lost / df["funded_amnt"]).clip(0, 1)


def score(df, bundle, use_lgd_tree=True):
    """PD, LGD, expected loss, expected profit and expected return for every row of df."""
    out = pd.DataFrame(index=df.index)
    raw = bundle["pd_model"].predict_proba(df[bundle["features"]])[:, 1]
    out["pd"] = apply_calibrator(bundle["calibrator"], raw)
    lgd_features = bundle.get("lgd_features", bundle["features"])
    if use_lgd_tree and bundle.get("lgd_model") is not None:
        out["lgd_pred"] = bundle["lgd_model"].predict(df[lgd_features])
    else:
        out["lgd_pred"] = bundle["average_lgd"]
    out["interest_if_repaid"] = interest_if_repaid(df["loan_amnt"], df["int_rate"])[0]
    out["expected_loss"] = out["pd"] * out["lgd_pred"] * df["loan_amnt"]
    out["expected_profit"] = (1 - out["pd"]) * out["interest_if_repaid"] - out["expected_loss"]
    out["expected_return"] = out["expected_profit"] / df["loan_amnt"]
    return out


# ---------------------------------------------------------------- reason codes
FRIENDLY = {
    "fico": "FICO score", "annual_inc": "annual income", "dti": "debt-to-income ratio",
    "loan_to_income": "loan-to-income ratio", "loan_amnt": "loan amount", "revol_util": "credit card utilisation (%)",
    "revol_bal": "revolving balance", "inq_last_6mths": "credit inquiries in the last 6 months",
    "credit_history_months": "months of credit history", "emp_years": "years in current job",
    "emp_length_missing": "employment length", "mths_since_last_delinq": "months since last delinquency",
    "delinq_2yrs": "delinquencies in the last 2 years", "pub_rec": "public records",
    "pub_rec_bankruptcies": "bankruptcies on record", "total_acc": "total credit accounts",
    "mort_acc": "mortgage accounts", "int_rate": "interest rate set by LendingClub (%)",
}
CATEGORY_LABEL = {"purpose": "loan purpose", "home_ownership": "home ownership",
                  "verification_status": "income verification"}
MONEY = {"annual_inc", "loan_amnt", "revol_bal"}
WHOLE_NUMBERS = {"fico", "inq_last_6mths", "credit_history_months", "emp_years", "mths_since_last_delinq",
                 "delinq_2yrs", "pub_rec", "pub_rec_bankruptcies", "total_acc", "mort_acc"}


def describe_condition(column, went_left, threshold, value_missing):
    """Turn one split on an applicant's path into plain English."""
    for cat, label in CATEGORY_LABEL.items():
        if column.startswith(cat + "_"):
            value = column[len(cat) + 1:]
            value = "a rare category" if value == "infrequent_sklearn" else value.replace("_", " ")
            return f"{label} is not {value}" if went_left else f"{label} is {value}"
    if column == "emp_length_missing":
        return "employment length given" if went_left else "employment length not given"
    label = FRIENDLY.get(column, column)
    if value_missing:
        return f"{label} not reported"
    if column in MONEY:
        return f"{label} of ${threshold:,.0f} or less" if went_left else f"{label} above ${threshold:,.0f}"
    if column in WHOLE_NUMBERS:
        cut = int(np.floor(threshold))
        return f"{label} of {cut} or less" if went_left else f"{label} of {cut + 1} or more"
    return f"{label} of {threshold:.2f} or less" if went_left else f"{label} above {threshold:.2f}"


def _base_feature(column):
    """purpose_car -> purpose; numeric columns stay as they are."""
    for cat in CATEGORICAL:
        if column.startswith(cat + "_"):
            return cat
    return column


def node_default_rates(pipeline, X, y):
    """The real (unweighted) default rate of the training loans that pass through each node."""
    tree = pipeline.named_steps["tree"]
    paths = tree.decision_path(pipeline.named_steps["prep"].transform(X))
    counts = np.asarray(paths.sum(axis=0)).ravel()
    defaults = np.asarray(paths.T @ np.asarray(y, dtype=float)).ravel()
    return defaults / np.maximum(counts, 1)


def reason_codes(pipeline, X, node_rates, max_reasons=4):
    """For each row: the splits on its path that raised the default rate, biggest rise first.

    Each feature (or category column) is used once, at its biggest rise, and at most max_reasons are kept.
    Returns one list per row of dicts: feature, reason text and rise in default rate.
    """
    prep, tree = pipeline.named_steps["prep"], pipeline.named_steps["tree"]
    columns = prep.get_feature_names_out()
    Xt = np.asarray(prep.transform(X), dtype=float)
    paths = tree.decision_path(Xt)
    t = tree.tree_
    results = []
    for i in range(Xt.shape[0]):
        nodes = np.sort(paths.indices[paths.indptr[i]:paths.indptr[i + 1]])
        best = {}
        for parent, child in zip(nodes[:-1], nodes[1:]):
            rise = node_rates[child] - node_rates[parent]
            if rise <= 0:
                continue
            f = t.feature[parent]
            base = _base_feature(columns[f])
            if base in best and best[base]["rise"] >= rise:
                continue
            went_left = child == t.children_left[parent]
            text = describe_condition(columns[f], went_left, t.threshold[parent], np.isnan(Xt[i, f]))
            best[base] = {"feature": FRIENDLY.get(base, CATEGORY_LABEL.get(base, base)), "reason": text, "rise": rise}
        results.append(sorted(best.values(), key=lambda r: -r["rise"])[:max_reasons])
    return results

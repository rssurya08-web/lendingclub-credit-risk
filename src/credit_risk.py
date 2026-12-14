"""Shared code for the LendingClub credit-risk project.

Notebooks 05-08, the API and the demo import this file, so every step that scores a loan
is written once. Everything here uses only what is known on the application day,
except realised_profit, which judges decisions afterwards.
"""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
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
def make_preprocessor(features, min_frequency=1000):
    """One-hot encode the categories (learned from training loans only) and pass numbers through."""
    categorical = [c for c in features if c in CATEGORICAL]
    numeric = [c for c in features if c not in CATEGORICAL]
    return ColumnTransformer(
        [("categories", OneHotEncoder(min_frequency=min_frequency, handle_unknown="infrequent_if_exist",
                                      sparse_output=False), categorical),
         ("numbers", "passthrough", numeric)],
        verbose_feature_names_out=False,
    )


def make_pd_model(features, min_frequency=1000, **tree_params):
    """One-hot encode the categories, pass numbers through, then a classification tree."""
    return Pipeline([("prep", make_preprocessor(features, min_frequency)),
                     ("tree", DecisionTreeClassifier(random_state=0, **tree_params))])


def make_forest_model(features, min_frequency=1000, **forest_params):
    """The same preparation as make_pd_model, then a random forest (notebook 07).

    Missing numbers are left as they are: scikit-learn (>= 1.4) forests, like single trees,
    learn at each split which side missing values should go.
    """
    params = {"n_estimators": 200, "random_state": 0, "n_jobs": -1, **forest_params}
    return Pipeline([("prep", make_preprocessor(features, min_frequency)),
                     ("forest", RandomForestClassifier(**params))])


# ---------------------------------------------------------------- other model families (notebook 08)
LOG_MONEY = ["annual_inc", "loan_amnt", "revol_bal"]  # skewed amounts: $200k vs $100k matters less than $40k vs $20k

# Directions a lender would insist on: a higher FICO score or income never raises the risk,
# more debt, more recent credit inquiries or a bigger loan for the income never lowers it.
RISK_DIRECTION = {"fico": -1, "annual_inc": -1, "dti": 1, "inq_last_6mths": 1, "loan_to_income": 1}


def make_linear_preprocessor(features, min_frequency=1000):
    """Preparation for models that need every column filled in and on one scale (logistic regression, KNN,
    linear regression). Trees and forests do not need this.

    Categories: one-hot, exactly as for the trees. Money columns: log, then scaled. Every other number:
    gaps filled with the training median plus a 0/1 "was missing" column, then scaled to mean 0 and
    standard deviation 1. Everything is learned from the training loans only.
    """
    categorical = [c for c in features if c in CATEGORICAL]
    money = [c for c in features if c in LOG_MONEY]
    numeric = [c for c in features if c not in CATEGORICAL and c not in LOG_MONEY]
    blocks = [("categories", OneHotEncoder(min_frequency=min_frequency, handle_unknown="infrequent_if_exist",
                                           sparse_output=False), categorical)]
    if money:
        blocks.append(("money", Pipeline([("fill", SimpleImputer(strategy="median", add_indicator=True)),
                                          ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                                          ("scale", StandardScaler())]), money))
    blocks.append(("numbers", Pipeline([("fill", SimpleImputer(strategy="median", add_indicator=True)),
                                        ("scale", StandardScaler())]), numeric))
    return ColumnTransformer(blocks, verbose_feature_names_out=False)


def make_logistic_model(features, C=1.0, l1_ratio=0.0, min_frequency=1000):
    """Logistic regression. l1_ratio=0 is the ridge-style (L2) penalty, l1_ratio=1 the lasso-style (L1) penalty;
    a smaller C means a stronger penalty."""
    model = LogisticRegression(C=C, l1_ratio=l1_ratio, solver="liblinear" if l1_ratio > 0 else "lbfgs",
                               max_iter=2000, random_state=0)
    return Pipeline([("prep", make_linear_preprocessor(features, min_frequency)), ("logistic", model)])


def make_boosting_model(features, min_frequency=1000, directions=True, **boost_params):
    """Gradient boosting (scikit-learn's HistGradientBoostingClassifier). Like the trees, it needs no scaling and
    handles missing values itself. With directions=True it must obey RISK_DIRECTION."""
    prep = make_preprocessor(features, min_frequency).set_output(transform="pandas")
    rules = {f: d for f, d in RISK_DIRECTION.items() if f in features} if directions else None
    params = {"random_state": 0, "early_stopping": False, **boost_params}
    return Pipeline([("prep", prep), ("boosting", HistGradientBoostingClassifier(monotonic_cst=rules, **params))])


class ChunkedKNeighborsClassifier(KNeighborsClassifier):
    """KNeighborsClassifier that scores rows in batches, so memory stays small however many loans are scored.

    Scoring 280,000 loans at once with k=400 would hold 112 million neighbour distances and indices
    (about 2 GB); batches of 20,000 need about 130 MB. The answers are identical.
    """

    def __init__(self, n_neighbors=100, *, chunk_size=20_000, n_jobs=None):
        super().__init__(n_neighbors=n_neighbors, n_jobs=n_jobs)
        self.chunk_size = chunk_size

    def predict_proba(self, X):
        X = np.asarray(X)
        score = super().predict_proba
        return np.vstack([score(X[i:i + self.chunk_size]) for i in range(0, len(X), self.chunk_size)])


def make_knn_model(features, n_neighbors=100, min_frequency=1000):
    """k-nearest neighbours: the PD is the default rate of the k most similar training borrowers."""
    return Pipeline([("prep", make_linear_preprocessor(features, min_frequency)),
                     ("knn", ChunkedKNeighborsClassifier(n_neighbors=n_neighbors, n_jobs=-1))])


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
# Plain-English wording for one split: (text if the applicant went left "<= cut", text if right "> cut")
_WHOLE = {
    "fico": ("FICO score of {a} or lower", "FICO score of {b} or higher"),
    "inq_last_6mths": ("{a} or fewer credit inquiries in the last 6 months",
                       "{b} or more credit inquiries in the last 6 months"),
    "delinq_2yrs": ("{a} or fewer delinquencies in the last 2 years", "{b} or more delinquencies in the last 2 years"),
    "pub_rec": ("{a} or fewer public records", "{b} or more public records"),
    "pub_rec_bankruptcies": ("{a} or fewer bankruptcies on record", "{b} or more bankruptcies on record"),
    "total_acc": ("{a} or fewer credit accounts in total", "{b} or more credit accounts in total"),
    "mort_acc": ("{a} or fewer mortgage accounts", "{b} or more mortgage accounts"),
    "emp_years": ("{a} or fewer years in the current job", "{b} or more years in the current job"),
    "mths_since_last_delinq": ("last delinquency {a} months ago or less", "last delinquency {b} or more months ago"),
}
_NONE = {  # wording when the cut is "0 or fewer"
    "inq_last_6mths": "no credit inquiries in the last 6 months",
    "delinq_2yrs": "no delinquencies in the last 2 years",
    "pub_rec": "no public records",
    "pub_rec_bankruptcies": "no bankruptcies on record",
    "mort_acc": "no mortgage accounts",
    "emp_years": "less than 1 year in the current job",
}
_PERCENT = {  # stored as percentages: 16.67 means 16.67%
    "dti": ("debt-to-income ratio of {v}% or less", "debt-to-income ratio above {v}%"),
    "revol_util": ("credit card utilisation of {v}% or less", "credit card utilisation above {v}%"),
    "int_rate": ("interest rate of {v}% or less", "interest rate above {v}%"),
}
_MONEY = {
    "annual_inc": ("annual income of ${m} or less", "annual income above ${m}"),
    "loan_amnt": ("loan amount of ${m} or less", "loan amount above ${m}"),
    "revol_bal": ("revolving balance of ${m} or less", "revolving balance above ${m}"),
}
_MISSING = {
    "emp_years": "years in the current job not given",
    "mths_since_last_delinq": "no delinquency on record",
    "revol_util": "credit card utilisation not reported",
    "dti": "debt-to-income ratio not reported",
    "credit_history_months": "length of credit history not reported",
    "pub_rec_bankruptcies": "bankruptcy record not reported",
    "loan_to_income": "income not reported",
}
_HOME = {"RENT": ("does not rent their home", "rents their home"),
         "MORTGAGE": ("does not have a mortgage", "has a mortgage"),
         "OWN": ("does not own their home outright", "owns their home outright"),
         "infrequent_sklearn": ("rents, owns or has a mortgage", "has a less common housing situation")}
_VERIFY = {"Verified": ("income not fully verified", "income verified by LendingClub"),
           "Source Verified": ("income source not verified", "income source verified"),
           "Not Verified": ("income verified in some way", "income not verified")}


def describe_condition(column, went_left, threshold, value_missing):
    """Turn one split on an applicant's path into a plain-English sentence."""
    side = 0 if went_left else 1
    if column.startswith("purpose_"):
        value = column[len("purpose_"):]
        if value == "infrequent_sklearn":
            return ("loan purpose is a common one", "loan purpose is a less common one")[side]
        value = value.replace("_", " ")
        return f"loan purpose is not {value}" if went_left else f"loan purpose is {value}"
    if column.startswith("home_ownership_"):
        value = column[len("home_ownership_"):]
        return _HOME.get(value, (f"home ownership is not {value}", f"home ownership is {value}"))[side]
    if column.startswith("verification_status_"):
        value = column[len("verification_status_"):]
        return _VERIFY.get(value, (f"income verification is not {value}", f"income verification is {value}"))[side]
    if column == "emp_length_missing":
        return ("employment length given", "employment length not given")[side]
    if value_missing:
        return _MISSING.get(column, f"{FRIENDLY.get(column, column)} not reported")
    if column == "loan_to_income":
        p = threshold * 100
        p = f"{p:.0f}" if p >= 10 else f"{p:.1f}"
        return (f"loan amount is {p}% of annual income or less", f"loan amount is more than {p}% of annual income")[side]
    if column == "credit_history_months":
        a = int(np.floor(threshold))
        return (f"credit history of {a} months (about {a / 12:.0f} years) or less",
                f"credit history of {a + 1} months (about {(a + 1) / 12:.0f} years) or more")[side]
    if column in _MONEY:
        return _MONEY[column][side].format(m=f"{threshold:,.0f}")
    if column in _PERCENT:
        return _PERCENT[column][side].format(v=f"{threshold:.1f}")
    if column in _WHOLE:
        a = int(np.floor(threshold))
        if went_left and a == 0 and column in _NONE:
            return _NONE[column]
        return _WHOLE[column][side].format(a=a, b=a + 1)
    label = FRIENDLY.get(column, column)
    return f"{label} of {threshold:.2f} or less" if went_left else f"{label} above {threshold:.2f}"


def _base_feature(column):
    """purpose_car -> purpose; missingindicator_dti -> dti; numeric columns stay as they are."""
    if column.startswith("missingindicator_"):
        return column[len("missingindicator_"):]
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


# ---------------------------------------------------------------- forest explanations (notebook 07)
_COUNT = {
    "inq_last_6mths": "{v} credit inquiries in the last 6 months",
    "delinq_2yrs": "{v} delinquencies in the last 2 years",
    "pub_rec": "{v} public records",
    "pub_rec_bankruptcies": "{v} bankruptcies on record",
    "total_acc": "{v} credit accounts in total",
    "mort_acc": "{v} mortgage accounts",
    "mths_since_last_delinq": "last delinquency {v} months ago",
}
_COUNT_ONE = {
    "inq_last_6mths": "1 credit inquiry in the last 6 months",
    "delinq_2yrs": "1 delinquency in the last 2 years",
    "pub_rec": "1 public record",
    "pub_rec_bankruptcies": "1 bankruptcy on record",
    "total_acc": "1 credit account in total",
    "mort_acc": "1 mortgage account",
    "mths_since_last_delinq": "last delinquency 1 month ago",
}
_PERCENT_VALUE = {"dti": "debt-to-income ratio of {v}%", "revol_util": "credit card utilisation of {v}%",
                  "int_rate": "interest rate of {v}%"}
_MONEY_VALUE = {"annual_inc": "annual income of ${m}", "loan_amnt": "loan amount of ${m}",
                "revol_bal": "revolving balance of ${m}"}


def describe_value(feature, value):
    """The applicant's own value of one feature, in plain English (a forest has no single cut-off to quote)."""
    if feature == "purpose":
        return f"loan purpose is {str(value).replace('_', ' ')}"
    if feature == "home_ownership":
        return {"RENT": "rents their home", "MORTGAGE": "has a mortgage",
                "OWN": "owns their home outright"}.get(str(value), f"home ownership is {value}")
    if feature == "verification_status":
        return {"Verified": "income verified by LendingClub", "Source Verified": "income source verified",
                "Not Verified": "income not verified"}.get(str(value), f"income verification is {value}")
    if feature == "emp_length_missing":
        return "employment length not given" if value == 1 else "employment length given"
    if pd.isna(value):
        return _MISSING.get(feature, f"{FRIENDLY.get(feature, feature)} not reported")
    if feature == "fico":
        return f"FICO score of {value:.0f}"
    if feature == "loan_to_income":
        return f"loan amount is {value * 100:.0f}% of annual income"
    if feature == "credit_history_months":
        return f"credit history of {value:.0f} months (about {value / 12:.0f} years)"
    if feature == "emp_years":
        if value < 1:
            return "less than 1 year in the current job"
        return "10 or more years in the current job" if value >= 10 else f"{value:.0f} years in the current job"
    if feature in _MONEY_VALUE:
        return _MONEY_VALUE[feature].format(m=f"{value:,.0f}")
    if feature in _PERCENT_VALUE:
        return _PERCENT_VALUE[feature].format(v=f"{value:.1f}")
    if feature in _COUNT:
        if round(value) == 1 and feature in _COUNT_ONE:
            return _COUNT_ONE[feature]
        return _COUNT[feature].format(v=f"{value:.0f}")
    return f"{FRIENDLY.get(feature, feature)} of {value:.2f}"


def forest_node_rates(pipeline, X, y):
    """node_default_rates for every tree of a forest: one array of real (unweighted) training default rates per tree."""
    forest = pipeline.named_steps["forest"]
    Xt = np.asarray(pipeline.named_steps["prep"].transform(X), dtype=np.float32)
    y = np.asarray(y, dtype=float)
    rates = []
    for tree in forest.estimators_:
        paths = tree.decision_path(Xt)
        counts = np.asarray(paths.sum(axis=0)).ravel()
        defaults = np.asarray(paths.T @ y).ravel()
        rates.append(defaults / np.maximum(counts, 1))
    return rates


def forest_contributions(pipeline, X, node_rates):
    """How much each feature moved each applicant's default rate, averaged over the forest's trees.

    The same idea as reason_codes, applied to every tree: each split on the applicant's path changes the
    real default rate of the training loans, and the change is credited to the feature the split used.
    Rises and falls are both kept, so each number is the feature's net effect. Category columns are added
    back to their feature (purpose_car -> purpose).

    Returns (base_rate, contributions): base_rate is the training default rate, and contributions is a
    DataFrame with one row per applicant and one column per feature, in default-rate points (0.01 = 1 point).
    base_rate + a row's sum = the average real default rate of the leaves the applicant reaches.
    """
    prep, forest = pipeline.named_steps["prep"], pipeline.named_steps["forest"]
    columns = prep.get_feature_names_out()
    Xt = np.asarray(prep.transform(X), dtype=np.float32)
    total = np.zeros((Xt.shape[0], len(columns)))
    base = 0.0
    for tree, rates in zip(forest.estimators_, node_rates):
        t = tree.tree_
        internal = np.flatnonzero(t.children_left >= 0)
        parent = np.full(t.node_count, -1)
        parent[t.children_left[internal]] = internal
        parent[t.children_right[internal]] = internal
        kids = np.flatnonzero(parent >= 0)
        credit = sparse.csr_matrix((rates[kids] - rates[parent[kids]], (kids, t.feature[parent[kids]])),
                                   shape=(t.node_count, len(columns)))
        total += (tree.decision_path(Xt) @ credit).toarray()
        base += rates[0]
    n = len(forest.estimators_)
    per_column = pd.DataFrame(total / n, index=X.index, columns=columns)
    per_feature = per_column.T.groupby([_base_feature(c) for c in columns], sort=False).sum().T
    return base / n, per_feature


def forest_reasons(X, contributions, max_reasons=4, min_rise=0.0):
    """For each row: the features whose net effect raised the default rate most, biggest first, at most max_reasons.

    A forest spreads small effects over many features, so it nearly always finds four that raised the rate a
    little. With min_rise > 0 (0.005 = half a point), smaller effects are not presented as reasons. The default,
    0, keeps notebook 07's behaviour.
    Returns one list per row of dicts: feature, reason text (the applicant's own value) and rise in default rate.
    """
    results = []
    for idx, row in contributions.iterrows():
        top = row[(row > 0) & (row >= min_rise)].sort_values(ascending=False).head(max_reasons)
        results.append([{"feature": FRIENDLY.get(f, CATEGORY_LABEL.get(f, f)),
                         "reason": describe_value(f, X.at[idx, f]), "rise": float(rise)}
                        for f, rise in top.items()])
    return results


# ---------------------------------------------------------------- logistic regression explanations (notebook 08)
def linear_reference(pipeline, X_train):
    """The average prepared training applicant: the point every logistic-regression reason is measured from."""
    return np.asarray(pipeline.named_steps["prep"].transform(X_train), dtype=float).mean(axis=0)


def linear_contributions(pipeline, X, reference):
    """Each feature's push on the log-odds of default, compared with the average training applicant.

    For every prepared column: weight x (applicant's value - average value). Category and "was missing"
    columns are added back to their feature. A positive number raises the risk; exp(number) is how many
    times it multiplies the odds of default. The intercept plus the reference push plus a row's sum
    gives the model's log-odds for that applicant exactly.
    """
    prep = pipeline.named_steps["prep"]
    weights = pipeline.named_steps["logistic"].coef_.ravel()
    columns = prep.get_feature_names_out()
    pushes = (np.asarray(prep.transform(X), dtype=float) - reference) * weights
    per_column = pd.DataFrame(pushes, index=X.index, columns=columns)
    return per_column.T.groupby([_base_feature(c) for c in columns], sort=False).sum().T


def linear_reasons(X, contributions, max_reasons=4, min_push=0.01):
    """For each row: the features that raised the odds of default most, biggest first, at most max_reasons.

    A feature counts as a reason only if it multiplies the odds by at least exp(min_push) (about x1.01),
    so tiny effects are not presented as reasons.
    Returns one list per row of dicts: feature, reason text (the applicant's own value) and odds multiplier.
    """
    results = []
    for idx, row in contributions.iterrows():
        top = row[row >= min_push].sort_values(ascending=False).head(max_reasons)
        results.append([{"feature": FRIENDLY.get(f, CATEGORY_LABEL.get(f, f)),
                         "reason": describe_value(f, X.at[idx, f]), "odds_multiplier": float(np.exp(push))}
                        for f, push in top.items()])
    return results


# ---------------------------------------------------------------- serving (notebook 06, the API and the demo)
# The API's field names, and the model column each one feeds
APPLICATION_FIELDS = {
    "loan_amount": "loan_amnt",
    "interest_rate": "int_rate",
    "purpose": "purpose",
    "annual_income": "annual_inc",
    "debt_to_income": "dti",
    "fico_score": "fico",
    "employment_years": "emp_years",
    "home_ownership": "home_ownership",
    "income_verification": "verification_status",
    "credit_history_years": "credit_history_months",  # converted to months
    "inquiries_last_6_months": "inq_last_6mths",
    "delinquencies_last_2_years": "delinq_2yrs",
    "months_since_last_delinquency": "mths_since_last_delinq",
    "public_records": "pub_rec",
    "bankruptcies": "pub_rec_bankruptcies",
    "total_credit_accounts": "total_acc",
    "revolving_balance": "revol_bal",
    "credit_card_utilisation": "revol_util",
}
TEXT_FIELDS = {"purpose", "home_ownership", "income_verification"}


def application_features(applications):
    """Turn applications written with the API's field names into the model's columns.

    Rebuilds exactly what notebooks 02-03 built: credit history in months, loan-to-income,
    the missing-employment flag and the merged home-ownership category. Missing optional
    values stay missing, as they were in training.
    """
    apps = pd.DataFrame(applications)
    missing = [f for f in APPLICATION_FIELDS if f not in apps.columns]
    if missing:
        raise ValueError(f"Missing application fields: {missing}")
    X = pd.DataFrame(index=apps.index)
    for field, column in APPLICATION_FIELDS.items():
        X[column] = apps[field] if field in TEXT_FIELDS else pd.to_numeric(apps[field], errors="coerce")
    X["credit_history_months"] = X["credit_history_months"] * 12
    X["home_ownership"] = X["home_ownership"].replace({"NONE": "OTHER", "ANY": "OTHER"})
    X["loan_to_income"] = X["loan_amnt"] / X["annual_inc"].where(X["annual_inc"] > 0)
    X["emp_length_missing"] = X["emp_years"].isna().astype(int)
    return X


def describe_model(bundle):
    """Plain-English wording about the PD model in a serving bundle, for the API and the demo.

    Returns a dict: model (what it is), reasons (how its reasons are found) and no_reasons (what to say
    when an applicant has none).
    """
    m = bundle["model_info"]["pd_model"]
    if m["type"] == "RandomForestClassifier":
        minimum = bundle.get("min_reason_rise", 0.0) * 100
        return {
            "model": f"a random forest of {m['trees']} decision trees",
            "reasons": (f"For each of the forest's {m['trees']} trees, every split on the applicant's path changes the "
                        "default rate of the training loans, and the change is credited to the feature the split "
                        "used. The credits are averaged over the trees. The features that raised the default rate "
                        f"most are the reasons, biggest first, at most four, each at least {minimum:.1f} points."),
            "no_reasons": f"No feature raised this applicant's default rate by {minimum:.1f} points or more.",
        }
    return {
        "model": f"a decision tree with {m['leaves']} leaves",
        "reasons": ("Reasons follow the applicant's path down the PD tree: each split that moved them into a group "
                    "with a higher default rate is a reason, biggest rise first, at most four."),
        "no_reasons": "No split on this applicant's path raised the default rate above the level before it.",
    }


def risk_bands(pd_values, bundle):
    """Risk band from 1 (safest tenth of 2014 loans by PD) to 10 (riskiest tenth).

    Isotonic calibration (the tree) gives many applicants exactly the same PD (one step). Each step gets
    the band of its middle percentile, so applicants with the same PD always share a band and
    a large step cannot squeeze a neighbouring band to nothing.
    Platt calibration (the forest) gives every applicant their own PD, so the band edges are simply
    the nine deciles of 2014 PDs (pd_band_edges).
    """
    pd_values = np.asarray(pd_values, dtype=float)
    if "pd_steps" in bundle:
        steps = bundle["pd_steps"]
        percentile = np.interp(pd_values, steps["values"], steps["mid_percentile"])
        return np.minimum(10, (percentile * 10).astype(int) + 1)
    return np.searchsorted(bundle["pd_band_edges"], pd_values, side="right") + 1


def decide(applications, bundle, min_expected_return=0.0):
    """Score applications and turn each one into a decision with reasons.

    A loan whose expected return reaches min_expected_return is approved. Any other loan is
    referred to an underwriter instead of being declined automatically, because in the
    2014-2015 backtests no automatic decline rule earned more than approving everyone
    (notebook 05). Reasons depend on the model in the bundle:
    - decision tree: the splits on the applicant's path that raised the default rate (notebook 05);
    - random forest: the features whose net effect over all the trees raised the default rate most,
      ignoring effects below the bundle's min_reason_rise (notebooks 07 and 09).
    """
    X = application_features(applications)
    s = score(X, bundle, use_lgd_tree=bundle.get("use_lgd_tree", True))
    pipeline, features = bundle["pd_model"], X[bundle["features"]]
    if "forest" in pipeline.named_steps:
        contributions = forest_contributions(pipeline, features, bundle["node_rates"])[1]
        reasons = forest_reasons(features, contributions, min_rise=bundle.get("min_reason_rise", 0.0))
    else:
        reasons = reason_codes(pipeline, features, bundle["node_rates"])
    bands = risk_bands(s["pd"].to_numpy(), bundle)
    results = []
    for i, idx in enumerate(X.index):
        row = s.loc[idx]
        er = float(row["expected_return"])
        approve = er >= min_expected_return
        shown = round(er, 4)  # the same rounded value is reported and quoted in the note
        note = (f"Expected return {shown:.1%} meets the {min_expected_return:.1%} cut-off" if approve else
                f"Expected return {shown:.1%} is below the {min_expected_return:.1%} cut-off")
        results.append({
            "decision": "approve" if approve else "refer",
            "decision_note": note,
            "probability_of_default": round(float(row["pd"]), 4),
            "loss_given_default": round(float(row["lgd_pred"]), 4),
            "interest_if_repaid": round(float(row["interest_if_repaid"]), 2),
            "expected_loss": round(float(row["expected_loss"]), 2),
            "expected_profit": round(float(row["expected_profit"]), 2),
            "expected_return": shown,
            "risk_band": int(bands[i]),
            "expected_return_percentile": round(
                float(np.searchsorted(bundle["return_quantiles"], er, side="right"))
                / len(bundle["return_quantiles"]) * 100, 1),
            "reasons": [{"reason": r["reason"], "raises_default_rate_by_points": round(float(r["rise"]) * 100, 1)}
                        for r in reasons[i]],
        })
    return results

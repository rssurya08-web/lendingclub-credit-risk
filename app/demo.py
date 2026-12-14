"""Streamlit demo: type in a loan application and see the decision and its reasons.

Run from the project folder, with the virtual environment active:

    streamlit run app/demo.py

It serves Random forest v1 (notebook 09) and can switch to the earlier decision tree v1 for comparison.
"""
from pathlib import Path
import sys

import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import credit_risk as cr  # noqa: E402

st.set_page_config(page_title="Credit decision demo", layout="wide")

MODEL_FILES = {
    "Random forest v1 (current model)": "serving_bundle_forest_v1.joblib",
    "Decision tree v1 (previous model)": "serving_bundle_v1.joblib",
}


@st.cache_resource
def load_bundle(file_name):
    return joblib.load(ROOT / "models" / file_name)


def money(x):
    return f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


def short(model_label):
    return model_label.split(" (")[0]


PURPOSES = ["debt_consolidation", "credit_card", "home_improvement", "other", "major_purchase", "small_business",
            "car", "medical", "moving", "vacation", "house", "wedding", "renewable_energy", "educational"]
HOMES = ["RENT", "MORTGAGE", "OWN", "OTHER"]
VERIFICATION = ["Not Verified", "Source Verified", "Verified"]
EMPLOYMENT = {"Not given": None, "Less than 1 year": 0, **{f"{n} years" if n > 1 else "1 year": n for n in range(1, 10)},
              "10 or more years": 10}

PRESETS = {
    "Typical applicant": {
        "loan_amount": 12000, "interest_rate": 12.5, "purpose": "debt_consolidation", "annual_income": 65000,
        "debt_to_income": 18.0, "fico_score": 700, "employment_years": 5, "home_ownership": "MORTGAGE",
        "income_verification": "Source Verified", "credit_history_years": 15.0, "inquiries_last_6_months": 0,
        "delinquencies_last_2_years": 0, "months_since_last_delinquency": None, "public_records": 0,
        "bankruptcies": 0, "total_credit_accounts": 25, "revolving_balance": 14000, "credit_card_utilisation": 55.0,
    },
    "Stretched applicant at a low rate": {
        "loan_amount": 20000, "interest_rate": 7.0, "purpose": "credit_card", "annual_income": 32000,
        "debt_to_income": 30.0, "fico_score": 665, "employment_years": None, "home_ownership": "RENT",
        "income_verification": "Not Verified", "credit_history_years": 4.0, "inquiries_last_6_months": 3,
        "delinquencies_last_2_years": 1, "months_since_last_delinquency": 10, "public_records": 0,
        "bankruptcies": 0, "total_credit_accounts": 9, "revolving_balance": 9000, "credit_card_utilisation": 85.0,
    },
}

# ------------------------------------------------------------------ which model
st.title("Credit decision demo")
model_label = st.radio("Model", options=list(MODEL_FILES), index=0, horizontal=True,
                       help="The random forest replaced the decision tree after beating it in a one-time test on "
                            "2015 loans. Switch to compare their answers for the same application.")
other_label = next(label for label in MODEL_FILES if label != model_label)
bundle, other_bundle = load_bundle(MODEL_FILES[model_label]), load_bundle(MODEL_FILES[other_label])
info, words = bundle["model_info"], cr.describe_model(bundle)
calibration = bundle["calibrator"]["method"]

caption = (f"{short(model_label)}: {words['model']} trained on 2010-2013 LendingClub loans, {calibration} calibration "
           "fitted on 2014 and tested once on 2015.")
test_2015 = info.get("test_2015")
if test_2015 and test_2015.get("roc_auc_gain_over_tree_v1") is not None:
    low, high = test_2015["gain_95_interval"]
    caption += (f" On 2015 loans it ranked risk better than the decision tree (ROC-AUC {test_2015['roc_auc']:.3f}, "
                f"a gain of {test_2015['roc_auc_gain_over_tree_v1']:+.3f}, 95% interval {low:+.3f} to {high:+.3f}).")
st.caption(caption + " Every result below is calculated live from the form on the left.")

# ------------------------------------------------------------------ the form
sb = st.sidebar
sb.header("Application")
preset_name = sb.selectbox("Start from an example", options=list(PRESETS), index=0)
p = PRESETS[preset_name]


def key(field):
    return f"{preset_name}-{field}"  # a new key per example, so choosing an example refills the form


application = {
    "loan_amount": sb.number_input("Loan amount ($)", min_value=1000, max_value=40000, value=p["loan_amount"],
                                   step=500, key=key("loan_amount")),
    "interest_rate": sb.number_input("Interest rate offered (% per year)", min_value=5.0, max_value=31.0,
                                     value=p["interest_rate"], step=0.25, key=key("interest_rate")),
    "purpose": sb.selectbox("Purpose", options=PURPOSES, index=PURPOSES.index(p["purpose"]), key=key("purpose")),
    "annual_income": sb.number_input("Annual income ($)", min_value=0, max_value=1000000, value=p["annual_income"],
                                     step=1000, key=key("annual_income")),
    "debt_to_income": sb.number_input("Debt-to-income ratio (%)", min_value=0.0, max_value=100.0,
                                      value=p["debt_to_income"], step=0.5, key=key("debt_to_income"),
                                      help="Monthly debt payments, excluding mortgage and this loan, as a % of monthly income"),
    "fico_score": sb.number_input("FICO score", min_value=300, max_value=850, value=p["fico_score"], step=1,
                                  key=key("fico_score")),
    "employment_years": EMPLOYMENT[sb.selectbox(
        "Years in current job", options=list(EMPLOYMENT),
        index=list(EMPLOYMENT.values()).index(p["employment_years"]), key=key("employment_years"))],
    "home_ownership": sb.selectbox("Home ownership", options=HOMES, index=HOMES.index(p["home_ownership"]),
                                   key=key("home_ownership")),
    "income_verification": sb.selectbox("Income verification", options=VERIFICATION,
                                        index=VERIFICATION.index(p["income_verification"]),
                                        key=key("income_verification")),
    "credit_history_years": sb.number_input("Years since first credit line", min_value=0.0, max_value=80.0,
                                            value=p["credit_history_years"], step=0.5, key=key("credit_history_years")),
    "inquiries_last_6_months": sb.number_input("Credit inquiries, last 6 months", min_value=0, max_value=50,
                                               value=p["inquiries_last_6_months"], step=1,
                                               key=key("inquiries_last_6_months")),
    "delinquencies_last_2_years": sb.number_input("Late payments (30+ days), last 2 years", min_value=0,
                                                  max_value=50, value=p["delinquencies_last_2_years"], step=1,
                                                  key=key("delinquencies_last_2_years")),
    "public_records": sb.number_input("Public records", min_value=0, max_value=50, value=p["public_records"],
                                      step=1, key=key("public_records")),
    "bankruptcies": sb.number_input("Bankruptcies", min_value=0, max_value=20, value=p["bankruptcies"], step=1,
                                    key=key("bankruptcies")),
    "total_credit_accounts": sb.number_input("Credit accounts ever opened", min_value=1, max_value=200,
                                             value=p["total_credit_accounts"], step=1,
                                             key=key("total_credit_accounts")),
    "revolving_balance": sb.number_input("Credit card balance ($)", min_value=0, max_value=2000000,
                                         value=p["revolving_balance"], step=500, key=key("revolving_balance")),
    "credit_card_utilisation": sb.number_input("Credit card utilisation (%)", min_value=0.0, max_value=200.0,
                                               value=p["credit_card_utilisation"], step=1.0,
                                               key=key("credit_card_utilisation")),
}
ever_late = sb.checkbox("Has had a late payment before", value=p["months_since_last_delinquency"] is not None,
                        key=key("ever_late"))
application["months_since_last_delinquency"] = (
    sb.number_input("Months since the last late payment", min_value=0, max_value=300,
                    value=p["months_since_last_delinquency"] if p["months_since_last_delinquency"] is not None else 24, step=1, key=key("months_since"))
    if ever_late else None
)

sb.header("Decision rule")
min_return = sb.slider("Approve if expected return is at least (%)", min_value=-5.0, max_value=10.0, value=0.0,
                       step=0.5, key="cut_off") / 100

# ------------------------------------------------------------------ the result
result = cr.decide([application], bundle, min_return)[0]
other = cr.decide([application], other_bundle, min_return)[0]

if result["decision"] == "approve":
    st.success(f"Approve. {result['decision_note']}.")
else:
    st.warning(f"Refer to an underwriter. {result['decision_note']}. The reasons below go with the referral.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Probability of default", f"{result['probability_of_default']:.1%}",
          help=f"Chance this loan defaults, from {words['model']} after {calibration} calibration")
c2.metric("Loss if it defaults", f"{result['loss_given_default']:.0%} of the loan",
          help="Share of the loan expected to be lost if the borrower defaults (LGD)")
c3.metric("Expected profit", money(result["expected_profit"]), f"{result['expected_return']:.1%} of the loan",
          help="(1 - PD) x interest if repaid - PD x LGD x loan amount")
c4.metric("Risk band", f"{result['risk_band']} of 10", help="1 = safest tenth of 2014 loans, 10 = riskiest tenth")

st.markdown(
    f"This loan's expected return is higher than **{result['expected_return_percentile']:.0f}%** of 2014 loans. "
    f"Across all 2014 loans, the realised return was **{info['market_return_2014']:.1%}** over the loans' life."
)
st.caption(
    f"For comparison, the {short(other_label).lower()} gives a probability of default of "
    f"{other['probability_of_default']:.1%}, expected profit of {money(other['expected_profit'])}, risk band "
    f"{other['risk_band']} of 10, and would **{other['decision']}**."
)

st.subheader("Reasons")
if result["reasons"]:
    st.markdown("\n".join(
        f"{i}. {r['reason'][0].upper() + r['reason'][1:]} (raised the default rate by "
        f"{r['raises_default_rate_by_points']:.1f} points)" for i, r in enumerate(result["reasons"], start=1)))
else:
    note = words["no_reasons"]
    if result["decision"] == "refer":
        note += " The referral is about price: at this interest rate, the expected return is below the cut-off."
    st.markdown(note)

with st.expander("How the numbers are calculated"):
    st.markdown(
        f"- **Interest if repaid**: 36 monthly payments at {application['interest_rate']:.2f}% on "
        f"{money(application['loan_amount'])} = {money(result['interest_if_repaid'])} of interest.\n"
        f"- **Expected loss** = PD × LGD × loan amount = {money(result['expected_loss'])}.\n"
        f"- **Expected profit** = (1 − PD) × interest if repaid − expected loss = {money(result['expected_profit'])}.\n"
        f"- **Reasons**: {words['reasons']}\n"
        "- **Why refer instead of decline**: in the 2014-2015 backtests no automatic decline rule earned more "
        "than approving everyone, so loans below the cut-off go to a person with the reasons attached."
    )

with st.expander("Model details"):
    st.json(info)

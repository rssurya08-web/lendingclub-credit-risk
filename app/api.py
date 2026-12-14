"""FastAPI service that scores one loan application.

Run from the project folder, with the virtual environment active:

    uvicorn app.api:app --reload

Then open http://127.0.0.1:8000 for a plain-English overview with a worked example,
or http://127.0.0.1:8000/docs to send your own applications.
"""
from html import escape
from pathlib import Path
import sys
from typing import Annotated

import joblib
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import credit_risk as cr  # noqa: E402
from schemas import EXAMPLE_APPLICATION, STRETCHED_APPLICATION, Application, ScoreResponse  # noqa: E402

BUNDLE_PATH = ROOT / "models" / "serving_bundle_forest_v1.joblib"
if not BUNDLE_PATH.exists():
    raise RuntimeError(f"{BUNDLE_PATH} not found: run notebooks/09_serve_forest_v1.ipynb first")
BUNDLE = joblib.load(BUNDLE_PATH)
WORDS = cr.describe_model(BUNDLE)  # plain-English wording about the model being served

DESCRIPTION = """
Send one loan application and get back a lending decision **with its reasons**.

**How to use this page**

1. Open **POST /score** below. An application is already filled in: choose another one from the **Examples** list, or edit any value.
2. Press **Execute**.
3. Scroll to **Server response**. The main fields are:
    - `decision`: **approve**, or **refer** to an underwriter (the model never declines on its own)
    - `probability_of_default`: the chance the loan is not repaid (0.108 means 10.8%)
    - `expected_profit`: what the loan should earn after likely losses, in dollars
    - `risk_band`: 1 is the safest tenth of 2014 borrowers, 10 the riskiest tenth
    - `reasons`: up to four plain-English reasons, biggest effect first

Enter something impossible (for example a FICO score of 900) and the service refuses it with code **422** and a message saying why.

The model is MODEL_WORDS, trained on 2010-2013 LendingClub loans, calibrated on 2014 and tested once on 2015.
For a plain-English overview with a worked example, open the [home page](/). For a point-and-click form, run
`streamlit run app/demo.py`.
""".replace("MODEL_WORDS", WORDS["model"])

TAGS = [
    {"name": "Decisions", "description": "Score a loan application"},
    {"name": "Service", "description": "Check that the service is running and which model it serves"},
]

EXAMPLES = {
    "typical": {"summary": "Typical applicant: approved", "value": EXAMPLE_APPLICATION},
    "stretched": {"summary": "Stretched applicant at a 7% rate: referred", "value": STRETCHED_APPLICATION},
}

app = FastAPI(
    title="LendingClub credit-risk decisions",
    version="1.0.0",
    description=DESCRIPTION,
    openapi_tags=TAGS,
    swagger_ui_parameters={
        "docExpansion": "list",          # show the endpoints straight away
        "defaultModelsExpandDepth": -1,  # hide the Schemas section at the bottom
        "tryItOutEnabled": True,         # the request can be edited without pressing "Try it out"
        "displayRequestDuration": True,  # show how long each answer took
    },
)


@app.post("/score", response_model=ScoreResponse, tags=["Decisions"], summary="Score one loan application",
          response_description="The decision, the numbers behind it, and up to four reasons")
def score_application(
    application: Annotated[Application, Body(openapi_examples=EXAMPLES)],
    min_expected_return: float = Query(
        0.0, ge=-1, le=1,
        description="Approve when expected profit per dollar lent is at least this. 0 = never lend at an expected loss; 0.02 = 2%"),
):
    """Returns the probability of default, the share of the loan lost if it defaults, expected profit,
    a decision (approve, or refer to an underwriter) and up to four reasons: the features that raised this
    applicant's default rate the most."""
    try:
        result = cr.decide([application.model_dump()], BUNDLE, min_expected_return)[0]
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err))
    return {**result, "model_version": BUNDLE["model_info"]["version"]}


@app.get("/health", tags=["Service"], summary="Is the service up, and which model is it serving?")
def health():
    return {"status": "ok", "model": BUNDLE["model_info"]}


# ------------------------------------------------------------------ plain-English home page
def _money(x):
    return f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


def _example_card(title, application, result):
    approve = result["decision"] == "approve"
    badge = ("Approve", "approve") if approve else ("Refer to an underwriter", "refer")
    employment = application["employment_years"]
    employment = "not given" if employment is None else ("10 or more years" if employment >= 10 else f"{employment} years")
    facts = [
        ("Loan", f"{_money(application['loan_amount'])} at {application['interest_rate']:.2f}% for 36 months"),
        ("Purpose", application["purpose"].replace("_", " ")),
        ("Annual income", _money(application["annual_income"])),
        ("FICO score", f"{application['fico_score']:.0f}"),
        ("Debt-to-income", f"{application['debt_to_income']:.1f}%"),
        ("Years in current job", employment),
        ("Credit inquiries, last 6 months", f"{application['inquiries_last_6_months']}"),
    ]
    facts_html = "".join(f"<tr><td>{escape(k)}</td><td>{escape(v)}</td></tr>" for k, v in facts)
    reasons_html = "".join(
        f"<li>{escape(r['reason'][0].upper() + r['reason'][1:])} "
        f"<span class='muted'>(+{r['raises_default_rate_by_points']:.1f} points)</span></li>"
        for r in result["reasons"])
    reasons_html = (f"<ol>{reasons_html}</ol>" if reasons_html
                    else f"<p class='note'>{escape(WORDS['no_reasons'])}</p>")
    return f"""
    <section class="card">
      <h2>{escape(title)}</h2>
      <div class="grid">
        <table class="facts">{facts_html}</table>
        <div>
          <p class="badge {badge[1]}">{badge[0]}</p>
          <p class="muted">{escape(result['decision_note'])}</p>
          <div class="numbers">
            <div><span>{result['probability_of_default']:.1%}</span>chance of default</div>
            <div><span>{result['loss_given_default']:.0%}</span>of the loan lost if it defaults</div>
            <div><span>{_money(result['expected_profit'])}</span>expected profit</div>
            <div><span>{result['risk_band']} of 10</span>risk band</div>
          </div>
        </div>
      </div>
      <h3>Reasons</h3>
      {reasons_html}
    </section>"""


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    typical, stretched = cr.decide([EXAMPLE_APPLICATION, STRETCHED_APPLICATION], BUNDLE)
    info = BUNDLE["model_info"]
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>LendingClub credit-risk decisions</title>
<style>
  body {{ font-family: system-ui, -apple-system, "Segoe UI", sans-serif; margin: 0; background: #f6f7f9; color: #1d2430; }}
  main {{ max-width: 960px; margin: 0 auto; padding: 32px 20px 48px; }}
  h1 {{ margin: 0 0 6px; font-size: 28px; }}
  h2 {{ margin: 0 0 14px; font-size: 19px; }}
  h3 {{ margin: 18px 0 6px; font-size: 15px; }}
  p.lead {{ margin: 0 0 18px; font-size: 16px; color: #3a4555; }}
  .steps {{ display: flex; gap: 12px; flex-wrap: wrap; margin: 0 0 22px; padding: 0; list-style: none; }}
  .steps li {{ flex: 1 1 200px; background: #fff; border: 1px solid #e1e5eb; border-radius: 8px; padding: 12px 14px; font-size: 14px; }}
  .steps b {{ display: block; margin-bottom: 2px; }}
  .buttons a {{ display: inline-block; margin: 0 10px 22px 0; padding: 10px 16px; border-radius: 6px; text-decoration: none; font-weight: 600; }}
  .primary {{ background: #1f5fbf; color: #fff; }}
  .secondary {{ background: #fff; color: #1f5fbf; border: 1px solid #1f5fbf; }}
  .card {{ background: #fff; border: 1px solid #e1e5eb; border-radius: 10px; padding: 20px 22px; margin-bottom: 18px; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 22px; }}
  @media (max-width: 720px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  table.facts {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
  table.facts td {{ padding: 6px 0; border-bottom: 1px solid #eef0f3; }}
  table.facts td:first-child {{ color: #5b6675; width: 52%; }}
  .badge {{ display: inline-block; margin: 0 0 6px; padding: 6px 12px; border-radius: 999px; font-weight: 700; font-size: 15px; }}
  .badge.approve {{ background: #e3f4e8; color: #17663a; }}
  .badge.refer {{ background: #fdf1dc; color: #8a5300; }}
  .numbers {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 10px; }}
  .numbers div {{ background: #f6f7f9; border-radius: 8px; padding: 10px 12px; font-size: 13px; color: #5b6675; }}
  .numbers span {{ display: block; font-size: 20px; font-weight: 700; color: #1d2430; }}
  ol {{ margin: 4px 0 0; padding-left: 22px; font-size: 14px; }}
  ol li {{ margin: 3px 0; }}
  .note {{ margin: 4px 0 0; font-size: 14px; }}
  .muted {{ color: #6b7685; font-size: 13px; }}
  footer {{ font-size: 13px; color: #6b7685; line-height: 1.6; }}
  code {{ background: #eef0f3; padding: 1px 5px; border-radius: 4px; }}
</style></head>
<body><main>
  <h1>LendingClub credit-risk decisions</h1>
  <p class="lead">Send one loan application and get back the chance it defaults, how much would be lost,
  the expected profit, a decision, and the reasons behind it.</p>
  <ul class="steps">
    <li><b>1. Risk</b>{escape(WORDS['model'][0].upper() + WORDS['model'][1:])} estimates the probability of default from the application.</li>
    <li><b>2. Money</b>Expected profit = interest if repaid, minus the likely loss if it is not.</li>
    <li><b>3. Decision</b>Approve, or refer to an underwriter. The model never declines on its own.</li>
    <li><b>4. Reasons</b>Up to four: the features that raised the applicant's default rate the most.</li>
  </ul>
  <div class="buttons">
    <a class="primary" href="/docs">Try your own application</a>
    <a class="secondary" href="/health">Service status</a>
  </div>
  {_example_card("Example 1: a typical applicant", EXAMPLE_APPLICATION, typical)}
  {_example_card("Example 2: a stretched applicant at a low rate", STRETCHED_APPLICATION, stretched)}
  <footer>
    Both examples are scored live by the model this service is running.<br>
    Model {escape(str(info['version']))}: {escape(WORDS['model'])} trained on 2010-2013 LendingClub loans,
    {escape(str(info['calibration']))}, tested once on 2015 loans.
    For a point-and-click form, run <code>streamlit run app/demo.py</code>.
  </footer>
</main></body></html>"""

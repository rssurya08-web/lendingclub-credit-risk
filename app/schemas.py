"""What the API accepts (one loan application) and what it returns (a decision with reasons).

Field names are plain English; src/credit_risk.py maps each one to the model column it feeds.
Optional fields may be left empty (null): the models were trained with missing values and
handle them the same way here.
"""
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

Purpose = Literal["debt_consolidation", "credit_card", "home_improvement", "other", "major_purchase",
                  "small_business", "car", "medical", "moving", "vacation", "house", "wedding",
                  "renewable_energy", "educational"]

EXAMPLE_APPLICATION = {
    "loan_amount": 12000, "interest_rate": 12.5, "purpose": "debt_consolidation",
    "annual_income": 65000, "debt_to_income": 18.0, "fico_score": 700, "employment_years": 5,
    "home_ownership": "MORTGAGE", "income_verification": "Source Verified", "credit_history_years": 15.0,
    "inquiries_last_6_months": 0, "delinquencies_last_2_years": 0, "months_since_last_delinquency": None,
    "public_records": 0, "bankruptcies": 0, "total_credit_accounts": 25, "revolving_balance": 14000,
    "credit_card_utilisation": 55.0,
}

STRETCHED_APPLICATION = {
    "loan_amount": 20000, "interest_rate": 7.0, "purpose": "credit_card", "annual_income": 32000,
    "debt_to_income": 30.0, "fico_score": 665, "employment_years": None, "home_ownership": "RENT",
    "income_verification": "Not Verified", "credit_history_years": 4.0, "inquiries_last_6_months": 3,
    "delinquencies_last_2_years": 1, "months_since_last_delinquency": 10, "public_records": 0,
    "bankruptcies": 0, "total_credit_accounts": 9, "revolving_balance": 9000, "credit_card_utilisation": 85.0,
}


class Application(BaseModel):
    """One application for a 36-month personal loan."""
    loan_amount: float = Field(gt=0, le=40000, description="Loan amount requested, in dollars")
    interest_rate: float = Field(gt=0, lt=40, description="Interest rate offered, % per year")
    purpose: Purpose = Field(description="What the loan is for")
    annual_income: float = Field(ge=0, description="Annual income, in dollars")
    debt_to_income: Optional[float] = Field(
        None, ge=0, le=100, description="Monthly debt payments (excluding mortgage and this loan) as a % of monthly income")
    fico_score: float = Field(ge=300, le=850, description="FICO credit score")
    employment_years: Optional[int] = Field(
        None, ge=0, le=10, description="Years in the current job: 0 = less than 1, 10 = 10 or more; empty if not given")
    home_ownership: Literal["RENT", "MORTGAGE", "OWN", "OTHER"]
    income_verification: Literal["Not Verified", "Source Verified", "Verified"]
    credit_history_years: Optional[float] = Field(None, ge=0, le=80, description="Years since the first credit line")
    inquiries_last_6_months: int = Field(0, ge=0, le=50, description="Credit inquiries in the last 6 months")
    delinquencies_last_2_years: int = Field(0, ge=0, le=50, description="Payments 30+ days late in the last 2 years")
    months_since_last_delinquency: Optional[float] = Field(
        None, ge=0, le=300, description="Months since the last late payment; empty if never late")
    public_records: int = Field(0, ge=0, le=50, description="Derogatory public records")
    bankruptcies: Optional[int] = Field(0, ge=0, le=20, description="Bankruptcies on record")
    total_credit_accounts: int = Field(ge=1, le=200, description="Credit accounts ever opened")
    revolving_balance: float = Field(0, ge=0, description="Total revolving (credit card) balance, in dollars")
    credit_card_utilisation: Optional[float] = Field(
        None, ge=0, le=200, description="Share of revolving credit in use, %")

    model_config = {"json_schema_extra": {"examples": [EXAMPLE_APPLICATION]}}


class Reason(BaseModel):
    reason: str = Field(description="Something about the applicant that raised their default rate, in plain English")
    raises_default_rate_by_points: float = Field(
        description="How much it raised the default rate, in percentage points (for the random forest: averaged over its trees)")


class ScoreResponse(BaseModel):
    decision: Literal["approve", "refer"] = Field(
        description="approve, or refer to an underwriter (the model never declines automatically)")
    decision_note: str
    probability_of_default: float = Field(description="Calibrated probability of default (PD)")
    loss_given_default: float = Field(description="Share of the loan expected to be lost if it defaults (LGD)")
    interest_if_repaid: float = Field(description="Total interest over 36 months if repaid on schedule, in dollars")
    expected_loss: float = Field(description="PD x LGD x loan amount, in dollars")
    expected_profit: float = Field(description="(1 - PD) x interest if repaid - expected loss, in dollars")
    expected_return: float = Field(description="Expected profit per dollar lent")
    risk_band: int = Field(description="1 = safest tenth of 2014 loans by PD, 10 = riskiest tenth")
    expected_return_percentile: float = Field(description="Share of 2014 loans with a lower expected return, %")
    reasons: List[Reason] = Field(description="Up to four, biggest rise first; the random forest shows only rises of at least 0.5 points")
    model_version: str

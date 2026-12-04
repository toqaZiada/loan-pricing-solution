from __future__ import annotations

MODEL_FEATURES = [
    "credit_score",
    "dbr",
    "income_band",
    "loan_term_months",
    "prior_contracts",
    "iscore",
]

NUMERIC_FEATURES = [
    "credit_score",
    "dbr",
    "loan_term_months",
    "prior_contracts",
    "iscore",
]

CATEGORICAL_FEATURES = ["income_band"]

FORBIDDEN_MODEL_COLUMNS = {
    "interest_rate",
    "default_flag",
    "days_past_due",
    "remaining_principal",
    "paid_installments",
    "outstanding_balance",
    "loan_status",
    "early_repayment_flag",
    "risk_segment",
    "ever_npl",
    "current_npl",
    "ever_write_off",
    "restructuring_spv",
    "region",
    "employment_type",
    "job_sector",
    "loan_amount",
    "loan_purpose",
}

INCOME_BAND_ORDER = [
    "<5K",
    "5K-10K",
    "10K-20K",
    "20K-40K",
    "40K-60K",
    "60K-100K",
    "100K+",
]


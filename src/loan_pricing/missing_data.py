from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

MISSING_GROUP_LABEL = "Missing"

BY_DESIGN = "Missing by design"
DATA_GAP = "Data gap"
GAP_OR_INVALID = "Data gap or value rejected by a validity rule"

MODEL_FEATURE = "Model feature"
MONITORING_ATTRIBUTE = "Monitoring attribute"
PRICING_FIELD = "Pricing field"
OUTCOME = "Outcome"
IDENTIFIER = "Identifier"


@dataclass(frozen=True)
class ColumnPolicy:
    """Declares why a column can be empty and what the pipeline does about it."""

    column: str
    role: str
    nature: str
    treatment: str


COLUMN_POLICIES: tuple[ColumnPolicy, ...] = (
    ColumnPolicy(
        "credit_score",
        MODEL_FEATURE,
        GAP_OR_INVALID,
        "Values outside the accepted score range are set to missing, then imputed "
        "with the training median inside the model pipeline. A missing indicator is "
        "added so the model can learn from the absence itself.",
    ),
    ColumnPolicy(
        "dbr",
        MODEL_FEATURE,
        GAP_OR_INVALID,
        "Values outside 0 to 100 are treated as missing because the source mixes "
        "units. Median imputation plus a missing indicator inside the model pipeline.",
    ),
    ColumnPolicy(
        "iscore",
        MODEL_FEATURE,
        GAP_OR_INVALID,
        "Bureau scores dated after the application are suppressed to prevent "
        "temporal leakage, then median imputed with a missing indicator.",
    ),
    ColumnPolicy(
        "prior_contracts",
        MODEL_FEATURE,
        GAP_OR_INVALID,
        "Negative counts are set to missing. Median imputation plus a missing "
        "indicator inside the model pipeline.",
    ),
    ColumnPolicy(
        "loan_term_months",
        MODEL_FEATURE,
        GAP_OR_INVALID,
        "Non-positive terms are set to missing. Median imputation plus a missing "
        "indicator inside the model pipeline.",
    ),
    ColumnPolicy(
        "income_band",
        MODEL_FEATURE,
        DATA_GAP,
        "Imputed with the most frequent training band inside the model pipeline. "
        "Bands never seen in training are encoded as all-zero rather than rejected.",
    ),
    ColumnPolicy(
        "region",
        MONITORING_ATTRIBUTE,
        DATA_GAP,
        "Never used as a model input. Reported as an explicit Missing group in the "
        "fairness audit so the gap cannot hide inside another group.",
    ),
    ColumnPolicy(
        "employment_type",
        MONITORING_ATTRIBUTE,
        DATA_GAP,
        "Never used as a model input, so an empty value cannot change a PD score. "
        "Reported as an explicit Missing group in the fairness audit.",
    ),
    ColumnPolicy(
        "loan_purpose",
        MONITORING_ATTRIBUTE,
        DATA_GAP,
        "Selects the comparable cohort for the rate card. Loans without a purpose "
        "fall back to the global reference cohort.",
    ),
    ColumnPolicy(
        "interest_rate",
        PRICING_FIELD,
        DATA_GAP,
        "A contract with no rate cannot be benchmarked. It is excluded from rate-card "
        "construction and reported under a separate pricing status.",
    ),
    ColumnPolicy(
        "recommended_rate",
        PRICING_FIELD,
        DATA_GAP,
        "Produced for every scored loan from the relative rate card.",
    ),
    ColumnPolicy(
        "pricing_gap_pp",
        PRICING_FIELD,
        BY_DESIGN,
        "Undefined when there is no positive contractual rate to compare against. "
        "Left empty on purpose and excluded from every gap average, because filling "
        "it with zero would understate the reported gap.",
    ),
    ColumnPolicy(
        "pd_score",
        OUTCOME,
        DATA_GAP,
        "Produced for every loan in the model population.",
    ),
    ColumnPolicy(
        "risk_tier",
        OUTCOME,
        DATA_GAP,
        "Derived from the PD score using validation cutoffs frozen before test "
        "evaluation.",
    ),
    ColumnPolicy(
        "default_flag",
        OUTCOME,
        DATA_GAP,
        "Loans without a repayment outcome are removed before model development.",
    ),
    ColumnPolicy(
        "loan_id",
        IDENTIFIER,
        DATA_GAP,
        "Rows without a loan identifier are quarantined during the relational load.",
    ),
    ColumnPolicy(
        "cust_id",
        IDENTIFIER,
        DATA_GAP,
        "Keeps one borrower inside a single split. A missing customer identifier "
        "would break group-aware splitting.",
    ),
)


def diagnostic_columns(
    policies: tuple[ColumnPolicy, ...] = COLUMN_POLICIES,
) -> list[str]:
    """Columns worth testing for informative missingness."""

    return [
        policy.column
        for policy in policies
        if policy.role in (MODEL_FEATURE, MONITORING_ATTRIBUTE)
    ]


def missing_mask(values: pd.Series) -> pd.Series:
    """Flags empty cells, treating blank text as missing rather than as a category."""

    mask = values.isna()
    if values.dtype == object or pd.api.types.is_string_dtype(values):
        blank = values.astype("string").str.strip().eq("")
        mask = mask | blank.fillna(False)
    return mask


def label_missing(values: pd.Series, label: str = MISSING_GROUP_LABEL) -> pd.Series:
    """Replaces empty cells with an explicit label so charts never drop them silently."""

    text = values.astype("string")
    return text.mask(missing_mask(values), label).astype("string")


def _status(
    role: str, nature: str, rate: float, warning_rate: float, critical_rate: float
) -> str:
    if nature == BY_DESIGN:
        return "By design"
    if rate <= 0:
        return "Complete"
    if role in (IDENTIFIER, OUTCOME):
        return "Critical"
    if rate >= critical_rate:
        return "Critical"
    if rate >= warning_rate:
        return "Warning"
    return "Info"


def build_missing_data_report(
    frame: pd.DataFrame,
    *,
    warning_rate: float = 0.05,
    critical_rate: float = 0.30,
    policies: tuple[ColumnPolicy, ...] = COLUMN_POLICIES,
) -> pd.DataFrame:
    """Column-level completeness with the reason for, and treatment of, each gap."""

    rows: list[dict[str, object]] = []
    total = int(len(frame))
    for policy in policies:
        if policy.column not in frame.columns:
            continue
        missing = int(missing_mask(frame[policy.column]).sum())
        rate = float(missing / total) if total else 0.0
        rows.append(
            {
                "column": policy.column,
                "role": policy.role,
                "rows": total,
                "present_rows": total - missing,
                "missing_rows": missing,
                "missing_rate": rate,
                "completeness": 1.0 - rate,
                "nature": policy.nature,
                "status": _status(
                    policy.role, policy.nature, rate, warning_rate, critical_rate
                ),
                "treatment": policy.treatment,
            }
        )
    report = pd.DataFrame(rows)
    if report.empty:
        return report
    return report.sort_values(
        ["missing_rate", "column"], ascending=[False, True]
    ).reset_index(drop=True)


def _two_proportion_test(
    first_successes: int, first_rows: int, second_successes: int, second_rows: int
) -> tuple[float, float]:
    if first_rows == 0 or second_rows == 0:
        return float("nan"), float("nan")
    pooled = (first_successes + second_successes) / (first_rows + second_rows)
    variance = pooled * (1 - pooled) * (1 / first_rows + 1 / second_rows)
    if variance <= 0:
        return float("nan"), float("nan")
    statistic = (
        first_successes / first_rows - second_successes / second_rows
    ) / math.sqrt(variance)
    return float(statistic), float(math.erfc(abs(statistic) / math.sqrt(2)))


def build_missingness_diagnostics(
    frame: pd.DataFrame,
    columns: list[str],
    *,
    minimum_group_rows: int = 100,
    significance: float = 0.01,
) -> pd.DataFrame:
    """Tests whether an empty cell is itself a risk signal.

    A column whose missing rows default at a materially different rate than its
    present rows carries information in the absence itself, so it must not be
    imputed silently: the model needs an explicit missing indicator for it.
    """

    rows: list[dict[str, object]] = []
    for column in columns:
        if column not in frame.columns:
            continue
        mask = missing_mask(frame[column])
        missing_rows = int(mask.sum())
        present_rows = int((~mask).sum())
        if missing_rows == 0:
            continue
        missing_defaults = int(frame.loc[mask, "default_flag"].sum())
        present_defaults = int(frame.loc[~mask, "default_flag"].sum())
        missing_rate = missing_defaults / missing_rows
        present_rate = present_defaults / present_rows if present_rows else float("nan")
        statistic, p_value = _two_proportion_test(
            missing_defaults, missing_rows, present_defaults, present_rows
        )
        if min(missing_rows, present_rows) < minimum_group_rows or math.isnan(p_value):
            signal = "Not testable"
        elif p_value < significance:
            signal = "Informative missingness"
        else:
            signal = "No material difference"
        rows.append(
            {
                "column": column,
                "missing_rows": missing_rows,
                "present_rows": present_rows,
                "missing_share": missing_rows / len(frame) if len(frame) else np.nan,
                "missing_default_rate": missing_rate,
                "present_default_rate": present_rate,
                "default_rate_gap_pp": (missing_rate - present_rate) * 100,
                "missing_average_pd": float(frame.loc[mask, "pd_score"].mean())
                if "pd_score" in frame.columns
                else np.nan,
                "present_average_pd": float(frame.loc[~mask, "pd_score"].mean())
                if "pd_score" in frame.columns
                else np.nan,
                "z_statistic": statistic,
                "p_value": p_value,
                "signal": signal,
            }
        )
    diagnostics = pd.DataFrame(rows)
    if diagnostics.empty:
        return diagnostics
    return diagnostics.sort_values("missing_share", ascending=False).reset_index(
        drop=True
    )

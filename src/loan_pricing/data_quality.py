from __future__ import annotations

import pandas as pd

from .config import Settings


def build_data_quality_report(frame: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    def add(
        category: str,
        check: str,
        value: float | int,
        status: str,
        explanation: str,
    ) -> None:
        rows.append(
            {
                "category": category,
                "check": check,
                "value": value,
                "status": status,
                "explanation": explanation,
            }
        )

    add("Population", "Loans with target", len(frame), "Info", "Rows joined to repayment status.")
    add(
        "Target",
        "Defaults",
        int(frame["default_flag"].sum()),
        "Warning",
        "The outcome is highly imbalanced.",
    )
    add(
        "Target",
        "Default rate",
        float(frame["default_flag"].mean()),
        "Warning",
        "AUC must be accompanied by precision-recall and calibration metrics.",
    )
    add(
        "Target",
        "Default flag equals DPD >= 91",
        int(frame["default_flag"].eq(frame["days_past_due"].ge(91).astype(int)).sum()),
        "Critical",
        "The label is a delinquency snapshot and requires a mature observation window.",
    )
    add(
        "Feature",
        "Credit score missing or invalid",
        int(
            (
                frame["credit_score"].isna()
                | (
                    frame["credit_score"].notna()
                    & ~frame["credit_score"].between(settings.score_min, settings.score_max)
                )
            ).sum()
        ),
        "Warning",
        "Invalid values are converted to missing before model preprocessing.",
    )
    add(
        "Feature",
        "DBR outside 0 to 100 or missing",
        int(
            (
                frame["dbr"].isna()
                | (
                    frame["dbr"].notna()
                    & ~frame["dbr"].between(settings.dbr_min, settings.dbr_max)
                )
            ).sum()
        ),
        "Critical",
        "DBR appears to contain mixed units and is not rescaled automatically.",
    )
    add(
        "Feature",
        "Future bureau score suppressed",
        int(
            (
                frame["iscore_raw"].notna()
                & frame["iscore"].isna()
                & frame["iscore_date"].notna()
                & frame["application_date"].notna()
                & frame["iscore_date"].gt(frame["application_date"])
            ).sum()
        ),
        "Critical",
        "Scores dated after application are excluded to prevent temporal leakage.",
    )
    add(
        "Pricing",
        "Zero-rate contracts",
        int(frame["interest_rate"].le(0).sum()),
        "Warning",
        "Zero-rate contracts are reported separately until promotional status is confirmed.",
    )
    add(
        "Coverage",
        "Rows missing income record",
        int(frame["income_band"].isna().sum()),
        "Warning",
        "Missing values are preserved and handled inside the model pipeline.",
    )
    add(
        "Coverage",
        "Rows missing behavior record",
        int(frame["prior_contracts"].isna().sum()),
        "Warning",
        "Confirm that prior_contracts was measured at application time.",
    )
    add(
        "Coverage",
        "Rows missing usable bureau score",
        int(frame["iscore"].isna().sum()),
        "Warning",
        "Includes missing and future-dated scores.",
    )
    return pd.DataFrame(rows)

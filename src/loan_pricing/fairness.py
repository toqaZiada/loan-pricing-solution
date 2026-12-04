from __future__ import annotations

import pandas as pd

from .missing_data import label_missing


def build_group_audit(
    frame: pd.DataFrame,
    group_columns: list[str],
    minimum_group_size: int,
) -> pd.DataFrame:
    audits: list[pd.DataFrame] = []
    for column in group_columns:
        source = frame.copy()
        source[column] = label_missing(source[column]).astype(str)
        summary = (
            source.groupby(column, dropna=False)
            .agg(
                loans=("loan_id", "size"),
                defaults=("default_flag", "sum"),
                actual_default_rate=("default_flag", "mean"),
                average_pd=("pd_score", "mean"),
                high_risk_share=("risk_tier", lambda values: (values == "High").mean()),
                average_recommended_rate=("recommended_rate", "mean"),
            )
            .reset_index()
            .rename(columns={column: "group"})
        )
        summary = summary.loc[summary["loans"] >= minimum_group_size].copy()
        summary["calibration_gap"] = (
            summary["average_pd"] - summary["actual_default_rate"]
        )
        summary.insert(0, "group_type", column)
        audits.append(summary)
    if not audits:
        return pd.DataFrame()
    return pd.concat(audits, ignore_index=True)


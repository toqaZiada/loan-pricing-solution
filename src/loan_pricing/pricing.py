from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .dataset import term_bucket


@dataclass
class RelativeRateCard:
    """Maps PD rank to the matching positive-rate rank in a comparable cohort."""

    minimum_rows: int = 100
    cohort_references: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    global_risk_scores: np.ndarray | None = None
    global_rates: np.ndarray | None = None

    @staticmethod
    def _cohort_key(purpose: object, bucket: object) -> str:
        return f"{purpose}||{bucket}"

    def fit(self, frame: pd.DataFrame) -> "RelativeRateCard":
        source = frame.copy()
        source["term_bucket"] = term_bucket(source["loan_term_months"]).to_numpy()
        positive = source.loc[
            source["interest_rate"].notna() & source["interest_rate"].gt(0)
        ].copy()
        if len(positive) < self.minimum_rows:
            raise ValueError("Not enough positive-rate contracts to create a relative rate card.")

        self.global_risk_scores = np.sort(source["pd_score"].dropna().to_numpy(dtype=float))
        self.global_rates = np.sort(positive["interest_rate"].to_numpy(dtype=float))
        self.cohort_references = {}
        for (purpose, bucket), group in source.groupby(
            ["loan_purpose", "term_bucket"], dropna=False
        ):
            rate_values = group.loc[group["interest_rate"].gt(0), "interest_rate"].dropna()
            risk_values = group["pd_score"].dropna()
            if len(rate_values) >= self.minimum_rows and len(risk_values) >= self.minimum_rows:
                self.cohort_references[self._cohort_key(purpose, bucket)] = {
                    "risk_scores": np.sort(risk_values.to_numpy(dtype=float)),
                    "rates": np.sort(rate_values.to_numpy(dtype=float)),
                }
        return self

    @staticmethod
    def _mapped_rate(score: float, risks: np.ndarray, rates: np.ndarray) -> float:
        position = np.searchsorted(risks, score, side="right")
        percentile = np.clip((position - 0.5) / len(risks), 0.01, 0.99)
        return float(np.quantile(rates, percentile))

    def recommend_one(self, pd_score: float, purpose: str, term_months: float) -> float:
        if self.global_risk_scores is None or self.global_rates is None:
            raise RuntimeError("The rate card must be fitted before scoring.")
        bucket = str(term_bucket(pd.Series([term_months])).iloc[0])
        reference = self.cohort_references.get(self._cohort_key(purpose, bucket))
        if reference is None:
            risks, rates = self.global_risk_scores, self.global_rates
        else:
            risks, rates = reference["risk_scores"], reference["rates"]
        return self._mapped_rate(float(pd_score), risks, rates)

    def recommend(self, frame: pd.DataFrame) -> np.ndarray:
        return np.array(
            [
                self.recommend_one(score, purpose, term)
                for score, purpose, term in zip(
                    frame["pd_score"],
                    frame["loan_purpose"],
                    frame["loan_term_months"],
                    strict=True,
                )
            ]
        )


def add_pricing_comparison(
    frame: pd.DataFrame, rate_card: RelativeRateCard, tolerance_pp: float
) -> pd.DataFrame:
    scored = frame.copy()
    scored["recommended_rate"] = rate_card.recommend(scored)
    comparable = scored["interest_rate"].notna() & scored["interest_rate"].gt(0)
    scored["pricing_gap_pp"] = np.where(
        comparable,
        scored["interest_rate"] - scored["recommended_rate"],
        np.nan,
    )

    conditions = [
        scored["interest_rate"].isna(),
        scored["interest_rate"].le(0),
        scored["pricing_gap_pp"].gt(tolerance_pp),
        scored["pricing_gap_pp"].lt(-tolerance_pp),
    ]
    choices = [
        "Not comparable",
        "Zero-rate review",
        "Over-priced",
        "Under-priced",
    ]
    scored["pricing_status"] = np.select(conditions, choices, default="Aligned")
    return scored


def tier_summary(frame: pd.DataFrame) -> pd.DataFrame:
    summary = (
        frame.groupby("risk_tier", observed=True)
        .agg(
            loans=("loan_id", "size"),
            defaults=("default_flag", "sum"),
            actual_default_rate=("default_flag", "mean"),
            average_pd=("pd_score", "mean"),
            average_actual_rate=("interest_rate", "mean"),
            average_recommended_rate=("recommended_rate", "mean"),
            average_pricing_gap_pp=("pricing_gap_pp", "mean"),
            zero_rate_share=("interest_rate", lambda values: values.le(0).mean()),
        )
        .reset_index()
    )
    positive_rates = (
        frame.loc[frame["interest_rate"].gt(0)]
        .groupby("risk_tier", observed=True)
        .agg(
            average_positive_actual_rate=("interest_rate", "mean"),
            average_comparable_recommended_rate=("recommended_rate", "mean"),
        )
        .reset_index()
    )
    return summary.merge(positive_rates, on="risk_tier", how="left")


def pricing_summary(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.groupby(["risk_tier", "pricing_status"], observed=True)
        .agg(
            loans=("loan_id", "size"),
            average_pd=("pd_score", "mean"),
            average_actual_rate=("interest_rate", "mean"),
            average_recommended_rate=("recommended_rate", "mean"),
            average_gap_pp=("pricing_gap_pp", "mean"),
        )
        .reset_index()
    )

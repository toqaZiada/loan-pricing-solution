from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Settings
from .constants import MODEL_FEATURES


@dataclass(frozen=True)
class PopulationMetadata:
    observation_cutoff: str
    latest_eligible_disbursement: str
    eligible_products: list[str]
    total_target_rows: int
    eligible_rows: int
    eligible_defaults: int
    eligible_default_rate: float


def select_model_population(
    frame: pd.DataFrame, settings: Settings
) -> tuple[pd.DataFrame, PopulationMetadata]:
    data = frame.loc[frame["default_flag"].notna()].copy()
    cutoff = data["disbursement_date"].max()
    if pd.isna(cutoff):
        raise ValueError("A valid disbursement date is required.")
    latest_eligible = cutoff - pd.Timedelta(days=settings.observation_days)
    mature = data.loc[data["disbursement_date"] <= latest_eligible].copy()

    product_defaults = mature.groupby("loan_purpose", dropna=False)[
        "default_flag"
    ].sum()
    eligible_products = product_defaults.loc[
        product_defaults >= settings.minimum_defaults_per_product
    ].index.tolist()
    if not eligible_products:
        raise ValueError(
            "No product has enough defaults for model development under the current rules."
        )
    eligible = mature.loc[mature["loan_purpose"].isin(eligible_products)].copy()
    eligible["default_flag"] = eligible["default_flag"].astype(int)

    metadata = PopulationMetadata(
        observation_cutoff=cutoff.date().isoformat(),
        latest_eligible_disbursement=latest_eligible.date().isoformat(),
        eligible_products=[str(value) for value in eligible_products],
        total_target_rows=int(len(data)),
        eligible_rows=int(len(eligible)),
        eligible_defaults=int(eligible["default_flag"].sum()),
        eligible_default_rate=float(eligible["default_flag"].mean()),
    )
    return eligible, metadata


def clean_permitted_features(frame: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    data = frame.copy()
    for score_column in ("credit_score", "iscore"):
        values = pd.to_numeric(data[score_column], errors="coerce")
        data[score_column] = values.where(
            values.between(settings.score_min, settings.score_max)
        )

    dbr = pd.to_numeric(data["dbr"], errors="coerce")
    data["dbr"] = dbr.where(dbr.between(settings.dbr_min, settings.dbr_max))

    term = pd.to_numeric(data["loan_term_months"], errors="coerce")
    data["loan_term_months"] = term.where(term > 0)

    prior = pd.to_numeric(data["prior_contracts"], errors="coerce")
    data["prior_contracts"] = prior.where(prior >= 0)
    income_band = data["income_band"].astype(object)
    data["income_band"] = income_band.where(pd.notna(income_band), np.nan)

    missing = sorted(set(MODEL_FEATURES) - set(data.columns))
    if missing:
        raise ValueError(f"Missing model features: {', '.join(missing)}")
    return data


def term_bucket(term_months: pd.Series | np.ndarray) -> pd.Series:
    values = pd.to_numeric(pd.Series(term_months), errors="coerce")
    labels = ["1-3", "4-6", "7-12", "13-24", "25-36", "37-60", "61+"]
    bucketed = pd.cut(
        values,
        bins=[0, 3, 6, 12, 24, 36, 60, np.inf],
        labels=labels,
        include_lowest=True,
    )
    return bucketed.astype("string").fillna("Unknown")

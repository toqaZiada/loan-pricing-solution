from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Settings:
    """Central, reviewable business and modeling assumptions."""

    observation_days: int = 90
    minimum_defaults_per_product: int = 20
    score_min: float = 1.0
    score_max: float = 850.0
    dbr_min: float = 0.0
    dbr_max: float = 100.0
    low_risk_quantile: float = 0.60
    high_risk_quantile: float = 0.90
    pricing_tolerance_pp: float = 5.0
    minimum_rate_card_rows: int = 100
    minimum_fairness_group_size: int = 100
    parsimony_auc_tolerance: float = 0.01
    random_state: int = 42

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from loan_pricing.config import Settings
from loan_pricing.constants import FORBIDDEN_MODEL_COLUMNS, MODEL_FEATURES
from loan_pricing.dataset import clean_permitted_features, term_bucket
from loan_pricing.modeling import assign_risk_tier
from loan_pricing.pricing import RelativeRateCard, add_pricing_comparison


class BusinessRuleTests(unittest.TestCase):
    def test_model_allowlist_has_no_forbidden_columns(self) -> None:
        self.assertTrue(set(MODEL_FEATURES).isdisjoint(FORBIDDEN_MODEL_COLUMNS))

    def test_invalid_feature_values_become_missing(self) -> None:
        frame = pd.DataFrame(
            {
                "credit_score": [0, 700, 999],
                "dbr": [-1, 40, 101],
                "income_band": ["<5K", "10K-20K", "100K+"],
                "loan_term_months": [12, 0, 24],
                "prior_contracts": [1, -1, 2],
                "iscore": [0, 720, 900],
            }
        )
        clean = clean_permitted_features(frame, Settings())
        self.assertTrue(pd.isna(clean.loc[0, "credit_score"]))
        self.assertEqual(clean.loc[1, "credit_score"], 700)
        self.assertTrue(pd.isna(clean.loc[2, "credit_score"]))
        self.assertTrue(pd.isna(clean.loc[0, "dbr"]))
        self.assertEqual(clean.loc[1, "dbr"], 40)
        self.assertTrue(pd.isna(clean.loc[2, "dbr"]))

    def test_tier_assignment_is_ordered(self) -> None:
        tiers = list(assign_risk_tier([0.01, 0.05, 0.20], 0.03, 0.10))
        self.assertEqual(tiers, ["Low", "Medium", "High"])

    def test_term_buckets(self) -> None:
        self.assertEqual(
            term_bucket(pd.Series([3, 6, 12, 24, 36, 60, 84])).tolist(),
            ["1-3", "4-6", "7-12", "13-24", "25-36", "37-60", "61+"],
        )

    def test_relative_rates_are_monotonic_with_pd(self) -> None:
        source = pd.DataFrame(
            {
                "pd_score": np.linspace(0.01, 0.30, 200),
                "interest_rate": np.linspace(20, 80, 200),
                "loan_purpose": ["Consumers Goods"] * 200,
                "loan_term_months": [12] * 200,
            }
        )
        card = RelativeRateCard(minimum_rows=20).fit(source)
        low = card.recommend_one(0.02, "Consumers Goods", 12)
        high = card.recommend_one(0.25, "Consumers Goods", 12)
        self.assertLess(low, high)

    def test_zero_rate_is_not_called_under_priced(self) -> None:
        source = pd.DataFrame(
            {
                "pd_score": np.linspace(0.01, 0.30, 200),
                "interest_rate": np.linspace(20, 80, 200),
                "loan_purpose": ["Consumers Goods"] * 200,
                "loan_term_months": [12] * 200,
            }
        )
        card = RelativeRateCard(minimum_rows=20).fit(source)
        scored = pd.DataFrame(
            {
                "pd_score": [0.10],
                "interest_rate": [0.0],
                "loan_purpose": ["Consumers Goods"],
                "loan_term_months": [12],
            }
        )
        result = add_pricing_comparison(scored, card, 5.0)
        self.assertEqual(result.loc[0, "pricing_status"], "Zero-rate review")
        self.assertTrue(pd.isna(result.loc[0, "pricing_gap_pp"]))


if __name__ == "__main__":
    unittest.main()

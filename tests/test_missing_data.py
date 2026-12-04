from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from loan_pricing.missing_data import (
    build_missing_data_report,
    build_missingness_diagnostics,
    label_missing,
    missing_mask,
)


def _frame(rows: int = 400, missing_defaults: int = 60) -> pd.DataFrame:
    """Half the rows have no credit score, and those rows default far more often."""

    half = rows // 2
    return pd.DataFrame(
        {
            "loan_id": [f"L{index}" for index in range(rows)],
            "credit_score": [700.0] * half + [np.nan] * half,
            "employment_type": ["خاص"] * half + [""] * half,
            "pricing_gap_pp": [1.0] * half + [np.nan] * half,
            "default_flag": [1] * 5 + [0] * (half - 5) + [1] * missing_defaults
            + [0] * (half - missing_defaults),
            "pd_score": [0.02] * half + [0.08] * half,
        }
    )


class MissingDataTests(unittest.TestCase):
    def test_blank_text_counts_as_missing(self) -> None:
        values = pd.Series(["خاص", "", "  ", None])
        self.assertEqual(list(missing_mask(values)), [False, True, True, True])

    def test_label_missing_replaces_empty_cells(self) -> None:
        labelled = label_missing(pd.Series(["خاص", "", None]), "Not disclosed")
        self.assertEqual(list(labelled), ["خاص", "Not disclosed", "Not disclosed"])

    def test_report_counts_and_grades_each_column(self) -> None:
        report = build_missing_data_report(_frame()).set_index("column")
        self.assertEqual(report.loc["credit_score", "missing_rows"], 200)
        self.assertAlmostEqual(report.loc["credit_score", "missing_rate"], 0.5)
        self.assertEqual(report.loc["credit_score", "status"], "Critical")
        self.assertEqual(report.loc["employment_type", "missing_rows"], 200)
        self.assertEqual(report.loc["loan_id", "status"], "Complete")

    def test_by_design_gaps_are_never_graded_critical(self) -> None:
        report = build_missing_data_report(_frame()).set_index("column")
        self.assertEqual(report.loc["pricing_gap_pp", "status"], "By design")

    def test_informative_missingness_is_detected(self) -> None:
        diagnostics = build_missingness_diagnostics(
            _frame(), ["credit_score"]
        ).set_index("column")
        self.assertEqual(diagnostics.loc["credit_score", "signal"], "Informative missingness")
        self.assertGreater(diagnostics.loc["credit_score", "default_rate_gap_pp"], 0)

    def test_matching_default_rates_are_not_flagged(self) -> None:
        frame = _frame(missing_defaults=5)
        diagnostics = build_missingness_diagnostics(frame, ["credit_score"]).set_index(
            "column"
        )
        self.assertEqual(
            diagnostics.loc["credit_score", "signal"], "No material difference"
        )

    def test_small_groups_are_reported_as_not_testable(self) -> None:
        frame = _frame()
        frame.loc[frame.index[:399], "credit_score"] = 700.0
        diagnostics = build_missingness_diagnostics(frame, ["credit_score"]).set_index(
            "column"
        )
        self.assertEqual(diagnostics.loc["credit_score", "signal"], "Not testable")

    def test_complete_columns_are_absent_from_diagnostics(self) -> None:
        frame = _frame()
        frame["credit_score"] = 700.0
        self.assertTrue(
            build_missingness_diagnostics(frame, ["credit_score"]).empty
        )


if __name__ == "__main__":
    unittest.main()

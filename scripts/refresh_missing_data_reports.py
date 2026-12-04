"""Rebuild the missing-data reports from the loaded database and scored loans.

``run_pipeline`` writes ``missing_data_report.csv`` and
``missingness_diagnostics.csv`` on every full run. This script produces the same
two files from artefacts that are already on disk, so the reports can be
refreshed without the source workbook.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from loan_pricing.config import Settings  # noqa: E402
from loan_pricing.database import read_model_view  # noqa: E402
from loan_pricing.dataset import (  # noqa: E402
    clean_permitted_features,
    select_model_population,
)
from loan_pricing.missing_data import (  # noqa: E402
    build_missing_data_report,
    build_missingness_diagnostics,
    diagnostic_columns,
)

SCORED_COLUMNS = [
    "loan_id",
    "data_split",
    "pd_score",
    "risk_tier",
    "recommended_rate",
    "pricing_gap_pp",
    "pricing_status",
]


def build_reports(
    database_path: Path, output_dir: Path, settings: Settings | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    settings = settings or Settings()
    population, _ = select_model_population(read_model_view(database_path), settings)
    population = clean_permitted_features(population, settings)

    scored_path = output_dir / "scored_loans.csv"
    scored_outputs = pd.read_csv(scored_path, usecols=SCORED_COLUMNS)
    frame = population.merge(scored_outputs, on="loan_id", how="left", validate="1:1")

    unscored = int(frame["pd_score"].isna().sum())
    if unscored:
        raise ValueError(
            f"{unscored:,} eligible loans have no score in {scored_path.name}. "
            "Re-run the full pipeline so both artefacts describe the same population."
        )

    report = build_missing_data_report(frame)
    diagnostics = build_missingness_diagnostics(frame, diagnostic_columns())
    report.to_csv(output_dir / "missing_data_report.csv", index=False)
    diagnostics.to_csv(output_dir / "missingness_diagnostics.csv", index=False)
    return report, diagnostics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--database", type=Path, default=ROOT / "database" / "loan_pricing.db"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    arguments = parser.parse_args()

    report, diagnostics = build_reports(arguments.database, arguments.output_dir)
    incomplete = report.loc[report["missing_rows"] > 0]
    print(f"Columns reviewed: {len(report)}")
    print(f"Columns with empty cells: {len(incomplete)}")
    print(
        incomplete[["column", "role", "missing_rows", "missing_rate", "status"]].to_string(
            index=False
        )
    )
    if not diagnostics.empty:
        print()
        print(
            diagnostics[
                ["column", "missing_rows", "default_rate_gap_pp", "p_value", "signal"]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()

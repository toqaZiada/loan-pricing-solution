from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from .config import Settings
from .constants import FORBIDDEN_MODEL_COLUMNS, MODEL_FEATURES
from .data_quality import build_data_quality_report
from .database import load_workbook_to_sqlite, read_model_view
from .dataset import clean_permitted_features, select_model_population
from .fairness import build_group_audit
from .missing_data import (
    build_missing_data_report,
    build_missingness_diagnostics,
    diagnostic_columns,
)
from .modeling import train_pd_model
from .pricing import (
    RelativeRateCard,
    add_pricing_comparison,
    pricing_summary,
    tier_summary,
)


def _json_ready(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def run_pipeline(
    input_path: Path,
    database_path: Path,
    output_dir: Path,
    artifact_dir: Path,
    schema_path: Path,
    settings: Settings | None = None,
) -> dict[str, object]:
    settings = settings or Settings()
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    load_summary = load_workbook_to_sqlite(input_path, database_path, schema_path)
    full = read_model_view(database_path)
    quality = build_data_quality_report(full, settings)
    if load_summary["load_issues"]:
        relational_issues = pd.DataFrame(load_summary["load_issues"]).rename(
            columns={
                "issue_type": "check",
                "row_count": "value",
                "severity": "status",
                "details": "explanation",
            }
        )
        relational_issues.insert(0, "category", "Relational load")
        quality = pd.concat(
            [
                relational_issues[
                    ["category", "check", "value", "status", "explanation"]
                ],
                quality,
            ],
            ignore_index=True,
        )
    population, population_metadata = select_model_population(full, settings)
    population = clean_permitted_features(population, settings)

    assert not (set(MODEL_FEATURES) & FORBIDDEN_MODEL_COLUMNS)
    training_result = train_pd_model(population, settings)
    scored = training_result["scored"]

    rate_card = RelativeRateCard(settings.minimum_rate_card_rows)
    rate_card.fit(scored.loc[scored["data_split"] == "train"])
    scored = add_pricing_comparison(scored, rate_card, settings.pricing_tolerance_pp)

    missing_report = build_missing_data_report(scored)
    missing_diagnostics = build_missingness_diagnostics(
        scored, diagnostic_columns()
    )
    tiers = tier_summary(scored)
    pricing = pricing_summary(scored)
    fairness = build_group_audit(
        scored,
        ["region", "employment_type"],
        settings.minimum_fairness_group_size,
    )
    default_by_month = (
        full.groupby(full["disbursement_date"].dt.to_period("M"))["default_flag"]
        .agg(loans="size", defaults="sum", default_rate="mean")
        .reset_index()
    )
    default_by_month["disbursement_month"] = default_by_month[
        "disbursement_date"
    ].astype(str)
    default_by_month = default_by_month.drop(columns="disbursement_date")

    export_columns = [
        "loan_id",
        "cust_id",
        "nid",
        "loan_purpose",
        "loan_term_months",
        "disbursement_date",
        "vintage",
        "region",
        "employment_type",
        "loan_amount",
        "interest_rate",
        "default_flag",
        "data_split",
        "pd_score",
        "risk_tier",
        "recommended_rate",
        "pricing_gap_pp",
        "pricing_status",
    ]
    scored.loc[:, export_columns].to_csv(output_dir / "scored_loans.csv", index=False)
    quality.to_csv(output_dir / "data_quality_report.csv", index=False)
    missing_report.to_csv(output_dir / "missing_data_report.csv", index=False)
    missing_diagnostics.to_csv(
        output_dir / "missingness_diagnostics.csv", index=False
    )
    tiers.to_csv(output_dir / "tier_summary.csv", index=False)
    pricing.to_csv(output_dir / "pricing_summary.csv", index=False)
    fairness.to_csv(output_dir / "fairness_audit.csv", index=False)
    default_by_month.to_csv(output_dir / "default_by_month.csv", index=False)
    training_result["model_comparison"].to_csv(
        output_dir / "model_comparison.csv", index=False
    )
    training_result["roc_curve"].to_csv(output_dir / "roc_curve.csv", index=False)
    training_result["calibration"].to_csv(output_dir / "calibration.csv", index=False)
    training_result["split_summary"].to_csv(
        output_dir / "split_summary.csv", index=False
    )
    training_result["feature_importance"].to_csv(
        output_dir / "feature_importance.csv", index=False
    )

    model_bundle = {
        "model": training_result["model"],
        "selected_model": training_result["selected_model"],
        "risk_thresholds": training_result["risk_thresholds"],
        "rate_card": rate_card,
        "settings": settings.to_dict(),
        "model_features": MODEL_FEATURES,
        "eligible_products": population_metadata.eligible_products,
    }
    joblib.dump(model_bundle, artifact_dir / "model_bundle.joblib")

    report = {
        "selected_model": training_result["selected_model"],
        "test_metrics": training_result["test_metrics"],
        "risk_thresholds": training_result["risk_thresholds"],
        "population": population_metadata.__dict__,
        "settings": settings.to_dict(),
        "database_load": load_summary,
        "limitations": [
            "The supplied target is a point-in-time 91+ DPD flag, not a fully observed 6- or 12-month default outcome.",
            "Only products with enough observed defaults are included in model development.",
            "DBR values outside 0 to 100 are treated as missing because the source appears to mix units.",
            "Zero-rate contracts are excluded from rate-card construction and reviewed separately.",
            "Protected attributes were not supplied, so complete protected-group fairness verification is not possible.",
        ],
    }
    (output_dir / "model_report.json").write_text(
        json.dumps(_json_ready(report), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build the risk-based loan pricing engine.")
    parser.add_argument("--input", required=True, type=Path, help="Source Excel workbook")
    parser.add_argument(
        "--database", type=Path, default=Path("database/loan_pricing.db")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--schema", type=Path, default=Path("sql/schema.sql"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = run_pipeline(
        input_path=args.input,
        database_path=args.database,
        output_dir=args.output_dir,
        artifact_dir=args.artifact_dir,
        schema_path=args.schema,
    )
    print(json.dumps(_json_ready(report), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

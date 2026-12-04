from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for folder in (HERE, ROOT / "src"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import ui  # noqa: E402
from loan_pricing.constants import CATEGORICAL_FEATURES  # noqa: E402
from loan_pricing.missing_data import label_missing  # noqa: E402
from loan_pricing.modeling import assign_risk_tier  # noqa: E402

st.set_page_config(
    page_title="Risk-Based Loan Pricing",
    page_icon=":material/finance:",
    layout="wide",
)

OUTPUTS = ROOT / "outputs"


@st.cache_data(ttl="30m")
def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(OUTPUTS / name)


@st.cache_data(ttl="30m")
def load_optional_csv(name: str) -> pd.DataFrame:
    path = OUTPUTS / name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(ttl="30m")
def load_report() -> dict[str, object]:
    return json.loads((OUTPUTS / "model_report.json").read_text(encoding="utf-8"))


@st.cache_data(ttl="30m")
def load_scored() -> pd.DataFrame:
    frame = load_csv("scored_loans.csv").copy()
    frame["risk_tier"] = pd.Categorical(
        frame["risk_tier"], categories=ui.RISK_TIERS, ordered=True
    )
    frame["employment_type"] = label_missing(
        frame["employment_type"], ui.NOT_DISCLOSED
    ).astype(str)
    frame["comparable"] = frame["interest_rate"].gt(0)
    return frame


@st.cache_resource
def load_bundle() -> dict[str, object]:
    return joblib.load(ROOT / "artifacts" / "model_bundle.joblib")


def readable_feature(name: str) -> str:
    """Turns a scikit-learn transformed feature name into something a reader can scan."""

    text = name.split("__", 1)[-1]
    if text.startswith("missingindicator_"):
        return f"{text.removeprefix('missingindicator_')} (missing flag)"
    for column in CATEGORICAL_FEATURES:
        if text.startswith(f"{column}_"):
            return f"{column} = {text[len(column) + 1 :]}"
    return text


def missing_report() -> pd.DataFrame:
    return load_optional_csv("missing_data_report.csv")


def overall_completeness(report: pd.DataFrame) -> float:
    """Cell-level completeness across reviewed columns, ignoring by-design blanks."""

    measured = report.loc[report["nature"] != "Missing by design"]
    if measured.empty or measured["rows"].sum() == 0:
        return float("nan")
    return 1 - measured["missing_rows"].sum() / measured["rows"].sum()


def filter_pills(label: str, options: list[str], key: str) -> list[str]:
    """A multi-select that falls back to the full set instead of emptying the page."""

    selected = st.pills(
        label, options, selection_mode="multi", default=options, key=key
    )
    return list(selected) if selected else options


LOAN_COLUMNS = {
    "loan_id": st.column_config.TextColumn("Loan", width="small"),
    "risk_tier": st.column_config.TextColumn("Tier", width="small"),
    "pd_score": st.column_config.ProgressColumn(
        "PD", format="percent", min_value=0.0, max_value=0.25, width="small"
    ),
    "interest_rate": st.column_config.NumberColumn(
        "Actual rate", format="%.2f%%", help="Contractual rate on the loan."
    ),
    "recommended_rate": st.column_config.NumberColumn(
        "Benchmark rate", format="%.2f%%", help="Relative benchmark from the rate card."
    ),
    "pricing_gap_pp": st.column_config.NumberColumn(
        "Gap (pp)",
        format="%+.2f",
        help="Empty when the contract has no positive rate to compare against.",
    ),
    "pricing_status": st.column_config.TextColumn("Status"),
    "employment_type": st.column_config.TextColumn("Employment"),
    "region": st.column_config.TextColumn("Region"),
    "loan_amount": st.column_config.NumberColumn("Amount", format="localized"),
    "loan_term_months": st.column_config.NumberColumn("Term (m)", width="small"),
    "default_flag": st.column_config.CheckboxColumn("Defaulted", width="small"),
    "cust_id": st.column_config.TextColumn("Customer", width="small"),
    "nid": st.column_config.TextColumn("National ID", width="small"),
    "loan_purpose": st.column_config.TextColumn("Purpose"),
    "disbursement_date": st.column_config.TextColumn("Disbursed", width="small"),
    "vintage": st.column_config.TextColumn("Vintage", width="small"),
    "data_split": st.column_config.TextColumn("Split", width="small"),
}


def executive_overview() -> None:
    st.title("Executive overview", icon=":material/dashboard:")
    st.caption(
        "Relative risk-based pricing. Rates are ranked benchmarks, not profit-optimal prices."
    )

    report = load_report()
    population = report["population"]
    metrics = report["test_metrics"]
    by_month = load_csv("default_by_month.csv")
    tier_data = load_csv("tier_summary.csv")
    completeness = overall_completeness(missing_report())

    with st.container(horizontal=True):
        st.metric("Eligible loans", ui.count(population["eligible_rows"]), border=True)
        st.metric(
            "Observed defaults", ui.count(population["eligible_defaults"]), border=True
        )
        st.metric(
            "Default rate",
            ui.percent(population["eligible_default_rate"]),
            border=True,
            help="Share of eligible loans at 91+ days past due.",
        )
        st.metric("Test AUC", f"{metrics['roc_auc']:.3f}", border=True)
        st.metric("Gini", f"{metrics['gini']:.3f}", border=True)
        st.metric(
            "Field completeness",
            ui.percent(completeness, 1) if pd.notna(completeness) else "—",
            border=True,
            help="Share of populated cells across reviewed columns, excluding fields "
            "that are empty by design. See the Missing data page.",
        )

    st.warning(
        "The outcome is a 91+ days-past-due snapshot. Newer loans are excluded using a "
        "90-day maturity rule, but a confirmed performance-window definition is still "
        "required before production use.",
        icon=":material/warning:",
    )

    left, right = st.columns(2)
    with left:
        ui.chart_card(
            "Default rate by disbursement month",
            ui.trend_line(
                by_month,
                "disbursement_month",
                "default_rate",
                value_title="Default rate",
            ),
        )
    with right:
        ui.chart_card(
            "Observed default rate by risk tier",
            ui.category_bar(
                tier_data,
                "risk_tier",
                "actual_default_rate",
                sort=ui.RISK_TIERS,
                palette=ui.TIER_COLORS,
                value_title="Default rate",
                percent_axis=True,
            ),
        )

    left, right = st.columns([1, 2])
    with left:
        with st.container(border=True, height="stretch"):
            st.markdown("**Model scope**")
            with st.container(horizontal=True):
                for product in population["eligible_products"]:
                    st.badge(product, icon=":material/check:", color="green")
            st.caption(
                f"Selected model: {report['selected_model']}. Observation cutoff "
                f"{population['observation_cutoff']}."
            )
    with right:
        with st.container(border=True, height="stretch"):
            st.markdown("**Material limitations**")
            for limitation in report["limitations"]:
                st.markdown(f":material/chevron_right: {limitation}")


def data_quality() -> None:
    st.title("Data quality review", icon=":material/fact_check:")
    quality = load_csv("data_quality_report.csv")

    counts = quality["status"].value_counts()
    with st.container(horizontal=True):
        for status in ("Critical", "Warning", "Info"):
            st.metric(
                f"{status} checks",
                ui.count(counts.get(status, 0)),
                border=True,
                icon=ui.STATUS_ICONS.get(status),
            )
        st.metric("Checks run", ui.count(len(quality)), border=True)

    statuses = sorted(quality["status"].unique())
    selected = filter_pills("Status", statuses, "quality_status")
    ui.table(
        quality.loc[quality["status"].isin(selected)],
        column_config={
            "category": st.column_config.TextColumn("Category", width="small"),
            "check": st.column_config.TextColumn("Check", width="medium"),
            "value": st.column_config.NumberColumn("Value", format="localized"),
            "status": st.column_config.TextColumn("Status", width="small"),
            "explanation": st.column_config.TextColumn("Explanation", width="large"),
        },
    )
    st.caption(
        "Invalid DBR and score values stay in the database for audit and are converted "
        "to missing only inside the model feature preparation."
    )


def missing_data() -> None:
    st.title("Missing data", icon=":material/rule:")
    st.caption(
        "Every empty cell is either a known data gap with a declared treatment, or "
        "empty by design. Nothing is filled in silently."
    )

    report = missing_report()
    if report.empty:
        st.info(
            "Run `python scripts/refresh_missing_data_reports.py` to build the "
            "completeness report from the loaded database.",
            icon=":material/info:",
        )
        return

    incomplete = report.loc[report["missing_rows"] > 0]
    gaps = incomplete.loc[incomplete["nature"] != "Missing by design"]
    worst = gaps.iloc[0] if not gaps.empty else None

    with st.container(horizontal=True):
        st.metric("Columns reviewed", ui.count(len(report)), border=True)
        st.metric(
            "Columns with gaps",
            ui.count(len(gaps)),
            border=True,
            help="Empty-by-design columns are excluded from this count.",
        )
        st.metric(
            "Field completeness",
            ui.percent(overall_completeness(report), 1),
            border=True,
        )
        st.metric(
            "Largest gap",
            f"{worst['column']}" if worst is not None else "—",
            delta=ui.percent(worst["missing_rate"], 1) if worst is not None else None,
            delta_color="inverse",
            delta_arrow="off",
            border=True,
            delta_description="of rows empty" if worst is not None else None,
        )

    left, right = st.columns([2, 3])
    with left:
        ui.chart_card(
            "Share of rows empty, by column",
            ui.ranked_bar(
                incomplete,
                "column",
                "missing_rate",
                value_title="Rows empty",
                percent_axis=True,
                height=max(200, 34 * len(incomplete)),
            ),
            stretch=True,
        )
    with right:
        with st.container(border=True, height="stretch"):
            st.markdown("**Treatment applied to each gap**")
            ui.table(
                report,
                column_order=[
                    "column",
                    "role",
                    "missing_rows",
                    "missing_rate",
                    "status",
                    "treatment",
                ],
                column_config={
                    "column": st.column_config.TextColumn("Column", width="medium"),
                    "role": st.column_config.TextColumn("Role", width="medium"),
                    "missing_rows": st.column_config.NumberColumn(
                        "Rows empty", format="localized"
                    ),
                    "missing_rate": st.column_config.ProgressColumn(
                        "Share empty", format="percent", min_value=0.0, max_value=1.0
                    ),
                    "status": st.column_config.TextColumn("Status", width="small"),
                    "treatment": st.column_config.TextColumn(
                        "Treatment", width="large"
                    ),
                },
                height=360,
            )

    diagnostics = load_optional_csv("missingness_diagnostics.csv")
    if diagnostics.empty:
        return

    st.subheader("Is the absence itself a signal?", icon=":material/psychology:")
    st.caption(
        "Each column is split into rows where the value is present and rows where it "
        "is empty, and the two observed default rates are compared with a two-proportion "
        "test. A material difference means the gap carries risk information, so the "
        "value must not be imputed without also flagging that it was missing."
    )

    informative = diagnostics.loc[diagnostics["signal"] == "Informative missingness"]
    comparison = pd.concat(
        [
            diagnostics[["column", "present_default_rate"]]
            .rename(columns={"present_default_rate": "default_rate"})
            .assign(rows="Value present"),
            diagnostics[["column", "missing_default_rate"]]
            .rename(columns={"missing_default_rate": "default_rate"})
            .assign(rows="Value empty"),
        ]
    )

    left, right = st.columns([3, 2])
    with left:
        ui.chart_card(
            "Observed default rate, present vs empty",
            ui.grouped_bar(
                comparison,
                "column",
                "default_rate",
                "rows",
                value_title="Default rate",
                series_title="Rows",
                series_order=["Value present", "Value empty"],
            ),
            stretch=True,
        )
    with right:
        with st.container(border=True, height="stretch"):
            st.markdown("**Test result**")
            ui.table(
                diagnostics,
                column_order=[
                    "column",
                    "default_rate_gap_pp",
                    "p_value",
                    "signal",
                ],
                column_config={
                    "column": st.column_config.TextColumn("Column", width="medium"),
                    "default_rate_gap_pp": st.column_config.NumberColumn(
                        "Gap (pp)",
                        format="%+.2f",
                        help="Default rate on empty rows minus default rate on populated rows.",
                    ),
                    "p_value": st.column_config.NumberColumn(
                        "p-value", format="%.1e", width="small"
                    ),
                    "signal": st.column_config.TextColumn("Signal", width="large"),
                },
            )

    if not informative.empty:
        columns = ", ".join(informative["column"])
        st.info(
            f"Informative missingness detected in: {columns}. The model pipeline adds a "
            "missing indicator alongside median imputation for every numeric feature, so "
            "the absence is carried into the model instead of being erased by the fill "
            "value. Monitoring attributes are reported as an explicit Missing group and "
            "are never used as model inputs.",
            icon=":material/lightbulb:",
        )


def model_performance() -> None:
    st.title("PD model performance", icon=":material/query_stats:")
    report = load_report()
    metrics = report["test_metrics"]

    with st.container(horizontal=True):
        for label, key, helper in (
            ("ROC AUC", "roc_auc", "Ranking power on the held-out test split."),
            ("Gini", "gini", "2 × AUC − 1."),
            ("Average precision", "average_precision", "Area under precision-recall."),
            ("Brier score", "brier_score", "Lower is better."),
            ("Log loss", "log_loss", "Lower is better."),
        ):
            st.metric(label, f"{metrics[key]:.4f}", border=True, help=helper)

    st.caption(f"Selected model: {report['selected_model']}")

    roc = load_csv("roc_curve.csv")
    if len(roc) > 400:
        step = len(roc) // 400 + 1
        roc = pd.concat([roc.iloc[::step], roc.tail(1)]).drop_duplicates()

    left, right = st.columns(2)
    with left:
        ui.chart_card(
            "ROC curve",
            ui.diagnostic_line(
                roc,
                "false_positive_rate",
                "true_positive_rate",
                x_title="False positive rate",
                y_title="True positive rate",
            ),
            "The dashed guide is a model with no ranking power.",
        )
    with right:
        calibration = load_csv("calibration.csv")
        maximum = float(
            max(
                calibration["average_predicted_pd"].max(),
                calibration["actual_default_rate"].max(),
            )
            * 1.1
        )
        ui.chart_card(
            "Calibration by decile",
            ui.diagnostic_line(
                calibration,
                "average_predicted_pd",
                "actual_default_rate",
                x_title="Average predicted PD",
                y_title="Actual default rate",
                maximum=maximum,
                with_points=True,
            ),
            "Points on the dashed guide mean predicted risk matches observed risk.",
        )

    left, right = st.columns([2, 3])
    with left:
        with st.container(border=True, height="stretch"):
            st.markdown("**Validation model comparison**")
            ui.table(
                load_csv("model_comparison.csv"),
                column_config={
                    "model": st.column_config.TextColumn("Model"),
                    "validation_roc_auc": st.column_config.NumberColumn(
                        "AUC", format="%.4f"
                    ),
                    "validation_gini": st.column_config.NumberColumn(
                        "Gini", format="%.4f"
                    ),
                    "validation_average_precision": st.column_config.NumberColumn(
                        "Avg precision", format="%.4f"
                    ),
                    "validation_brier_score": st.column_config.NumberColumn(
                        "Brier", format="%.4f"
                    ),
                    "validation_log_loss": st.column_config.NumberColumn(
                        "Log loss", format="%.4f"
                    ),
                },
            )
            st.caption(
                "The simplest model within the parsimony tolerance of the best AUC is "
                "selected."
            )
    with right:
        importance = load_csv("feature_importance.csv").head(15)
        importance = importance.assign(
            feature=importance["feature"].map(readable_feature)
        )
        ui.chart_card(
            "Top transformed features",
            ui.ranked_bar(
                importance,
                "feature",
                "importance",
                value_title="Absolute effect",
                height=max(220, 26 * len(importance)),
            ),
            "Signed effects are logistic-regression coefficients. Missing-indicator "
            "features appear separately where the source field was unavailable.",
        )


def risk_tiers() -> None:
    st.title("Risk tier analysis", icon=":material/stacked_bar_chart:")
    tier_data = load_csv("tier_summary.csv")
    thresholds = load_report()["risk_thresholds"]

    with st.container(horizontal=True):
        for tier in ui.RISK_TIERS:
            row = tier_data.loc[tier_data["risk_tier"] == tier]
            if row.empty:
                continue
            row = row.iloc[0]
            st.metric(
                f"{tier} tier",
                ui.count(row["loans"]),
                delta=ui.percent(row["actual_default_rate"]),
                delta_color="off",
                delta_arrow="off",
                delta_description="observed default rate",
                border=True,
            )
        st.metric(
            "Low / Medium cutoff", ui.percent(thresholds["low_to_medium"]), border=True
        )
        st.metric(
            "Medium / High cutoff",
            ui.percent(thresholds["medium_to_high"]),
            border=True,
        )

    left, right = st.columns(2)
    with left:
        ui.chart_card(
            "Loans by risk tier",
            ui.category_bar(
                tier_data,
                "risk_tier",
                "loans",
                sort=ui.RISK_TIERS,
                palette=ui.TIER_COLORS,
                value_title="Loans",
            ),
        )
    with right:
        ui.chart_card(
            "Average PD by risk tier",
            ui.category_bar(
                tier_data,
                "risk_tier",
                "average_pd",
                sort=ui.RISK_TIERS,
                palette=ui.TIER_COLORS,
                value_title="Average PD",
                percent_axis=True,
            ),
        )

    with st.container(border=True):
        st.markdown("**Tier summary**")
        ui.table(
            tier_data,
            column_config={
                "risk_tier": st.column_config.TextColumn("Tier", width="small"),
                "loans": st.column_config.NumberColumn("Loans", format="localized"),
                "defaults": st.column_config.NumberColumn(
                    "Defaults", format="localized"
                ),
                "actual_default_rate": st.column_config.NumberColumn(
                    "Default rate", format="percent"
                ),
                "average_pd": st.column_config.NumberColumn(
                    "Average PD", format="percent"
                ),
                "average_actual_rate": st.column_config.NumberColumn(
                    "Avg actual rate", format="%.2f%%"
                ),
                "average_recommended_rate": st.column_config.NumberColumn(
                    "Avg benchmark rate", format="%.2f%%"
                ),
                "average_pricing_gap_pp": st.column_config.NumberColumn(
                    "Avg gap (pp)", format="%+.2f"
                ),
                "zero_rate_share": st.column_config.NumberColumn(
                    "Zero-rate share", format="percent"
                ),
                "average_positive_actual_rate": st.column_config.NumberColumn(
                    "Avg rate, comparable", format="%.2f%%"
                ),
                "average_comparable_recommended_rate": st.column_config.NumberColumn(
                    "Avg benchmark, comparable", format="%.2f%%"
                ),
            },
        )
        st.caption(
            "Tier cutoffs were estimated on the validation split and frozen before test "
            "evaluation."
        )


def pricing_benchmark() -> None:
    st.title("Relative pricing benchmark", icon=":material/price_change:")
    scored = load_scored()

    with st.container(border=True):
        tiers = filter_pills("Risk tier", ui.RISK_TIERS, "pricing_tier")
        statuses = filter_pills(
            "Pricing status", sorted(scored["pricing_status"].unique()), "pricing_status"
        )

    filtered = scored.loc[
        scored["risk_tier"].isin(tiers) & scored["pricing_status"].isin(statuses)
    ]
    comparable = filtered.loc[filtered["comparable"]]

    with st.container(horizontal=True):
        st.metric("Loans", ui.count(len(filtered)), border=True)
        st.metric(
            "Comparable loans",
            ui.count(len(comparable)),
            border=True,
            help="Contracts with a positive rate that can be benchmarked.",
        )
        st.metric(
            "Zero-rate review",
            ui.count(len(filtered) - len(comparable)),
            border=True,
            help="No positive contractual rate, so no gap can be computed.",
        )
        st.metric(
            "Average actual rate", ui.rate(comparable["interest_rate"].mean()), border=True
        )
        st.metric(
            "Average benchmark rate",
            ui.rate(comparable["recommended_rate"].mean()),
            border=True,
        )
        st.metric(
            "Average gap", ui.points(comparable["pricing_gap_pp"].mean()), border=True
        )

    counts = (
        filtered["pricing_status"]
        .value_counts()
        .rename_axis("pricing_status")
        .reset_index(name="loans")
    )
    ui.chart_card(
        "Relative pricing classification",
        ui.category_bar(
            counts,
            "pricing_status",
            "loans",
            sort=[key for key in ui.PRICING_STATUS_COLORS],
            palette=ui.PRICING_STATUS_COLORS,
            value_title="Loans",
        ),
    )

    with st.container(border=True):
        st.markdown("**Widest pricing gaps**")
        ui.table(
            filtered[
                [
                    "loan_id",
                    "risk_tier",
                    "pd_score",
                    "interest_rate",
                    "recommended_rate",
                    "pricing_gap_pp",
                    "pricing_status",
                ]
            ].sort_values("pricing_gap_pp", ascending=False),
            column_config=LOAN_COLUMNS,
            height=420,
        )
        st.caption(
            "An empty gap means the contract carries no positive rate, so it is reported "
            "for review instead of being scored as aligned. Benchmark rates are relative "
            "positions built from positive-rate training contracts, not profit-optimal "
            "prices."
        )


def fairness_audit() -> None:
    st.title("Fairness and group monitoring", icon=":material/balance:")
    audit = load_csv("fairness_audit.csv")

    group_type = st.segmented_control(
        "Audit group",
        sorted(audit["group_type"].unique()),
        default=sorted(audit["group_type"].unique())[0],
        key="fairness_group",
    )
    if group_type is None:
        group_type = sorted(audit["group_type"].unique())[0]

    selected = audit.loc[audit["group_type"] == group_type].sort_values(
        "loans", ascending=False
    )
    missing_group = selected.loc[selected["group"] == "Missing"]

    with st.container(horizontal=True):
        st.metric("Groups above the size floor", ui.count(len(selected)), border=True)
        st.metric("Loans covered", ui.count(selected["loans"].sum()), border=True)
        st.metric(
            "Widest high-risk share",
            ui.percent(selected["high_risk_share"].max(), 1),
            border=True,
        )
        if not missing_group.empty:
            st.metric(
                "Reported as Missing",
                ui.count(missing_group["loans"].iloc[0]),
                delta=ui.percent(missing_group["high_risk_share"].iloc[0], 1),
                delta_color="off",
                delta_arrow="off",
                delta_description="high-risk share",
                border=True,
                help="Rows with no recorded value are audited as their own group.",
            )

    ui.chart_card(
        "High-risk share by group (largest 15 groups)",
        ui.ranked_bar(
            selected.head(15),
            "group",
            "high_risk_share",
            value_title="High-risk share",
            percent_axis=True,
            height=max(220, 26 * min(len(selected), 15)),
        ),
    )

    with st.container(border=True):
        st.markdown("**Group audit**")
        ui.table(
            selected,
            column_order=[
                "group",
                "loans",
                "defaults",
                "actual_default_rate",
                "average_pd",
                "high_risk_share",
                "average_recommended_rate",
                "calibration_gap",
            ],
            column_config={
                "group": st.column_config.TextColumn("Group"),
                "loans": st.column_config.NumberColumn("Loans", format="localized"),
                "defaults": st.column_config.NumberColumn(
                    "Defaults", format="localized"
                ),
                "actual_default_rate": st.column_config.NumberColumn(
                    "Default rate", format="percent"
                ),
                "average_pd": st.column_config.NumberColumn(
                    "Average PD", format="percent"
                ),
                "high_risk_share": st.column_config.ProgressColumn(
                    "High-risk share", format="percent", min_value=0.0, max_value=1.0
                ),
                "average_recommended_rate": st.column_config.NumberColumn(
                    "Avg benchmark rate", format="%.2f%%"
                ),
                "calibration_gap": st.column_config.NumberColumn(
                    "Calibration gap", format="%+.4f"
                ),
            },
            height=380 if len(selected) > 9 else "auto",
        )

    st.warning(
        "Region and employment are used only for post-model monitoring. Protected "
        "attributes such as age and gender were not supplied, so complete "
        "protected-group fairness cannot be confirmed.",
        icon=":material/gavel:",
    )


def borrower_simulator() -> None:
    st.title("Borrower risk simulator", icon=":material/calculate:")
    bundle = load_bundle()
    st.caption("Model scope: " + ", ".join(bundle["eligible_products"]))

    left, right = st.columns(2)
    with left:
        with st.container(border=True, height="stretch"):
            st.markdown("**Bureau and affordability**")
            missing_credit = st.toggle("Credit score unavailable", key="sim_no_credit")
            credit_score = st.number_input(
                "Credit score", 1.0, 850.0, 700.0, disabled=missing_credit
            )
            missing_dbr = st.toggle("DBR unavailable", key="sim_no_dbr")
            dbr = st.number_input("DBR (%)", 0.0, 100.0, 35.0, disabled=missing_dbr)
            missing_iscore = st.toggle("iScore unavailable", key="sim_no_iscore")
            iscore = st.number_input(
                "iScore", 1.0, 850.0, 700.0, disabled=missing_iscore
            )
    with right:
        with st.container(border=True, height="stretch"):
            st.markdown("**Application**")
            income_band = st.selectbox(
                "Income band",
                ["<5K", "5K-10K", "10K-20K", "20K-40K", "40K-60K", "60K-100K", "100K+"],
            )
            term = st.number_input("Loan term (months)", 1, 84, 12)
            prior = st.number_input("Prior contracts", 0, 500, 1)

    unavailable = sum([missing_credit, missing_dbr, missing_iscore])
    if unavailable:
        st.info(
            f"{unavailable} of 6 inputs marked unavailable. Each one is median-imputed "
            "and flagged with a missing indicator, exactly as in training.",
            icon=":material/rule:",
        )

    if st.button(
        "Calculate risk and relative rate",
        type="primary",
        icon=":material/play_arrow:",
    ):
        input_frame = pd.DataFrame(
            [
                {
                    "credit_score": np.nan if missing_credit else credit_score,
                    "dbr": np.nan if missing_dbr else dbr,
                    "income_band": income_band,
                    "loan_term_months": term,
                    "prior_contracts": prior,
                    "iscore": np.nan if missing_iscore else iscore,
                }
            ]
        )
        probability = float(bundle["model"].predict_proba(input_frame)[0, 1])
        thresholds = bundle["risk_thresholds"]
        tier = str(
            assign_risk_tier(
                [probability],
                thresholds["low_to_medium"],
                thresholds["medium_to_high"],
            )[0]
        )
        recommended = bundle["rate_card"].recommend_one(
            probability, bundle["eligible_products"][0], term
        )
        with st.container(horizontal=True):
            st.metric(
                "Probability of default", ui.percent(probability), border=True
            )
            st.metric("Risk tier", tier, border=True)
            st.metric(
                "Relative benchmark rate", ui.rate(recommended), border=True
            )
        st.caption("This result is a model prototype and requires credit-policy review.")


def loan_explorer() -> None:
    st.title("Scored loan explorer", icon=":material/table_rows:")
    scored = load_scored()

    with st.container(border=True):
        tiers = filter_pills("Tier", ui.RISK_TIERS, "explorer_tier")
        statuses = filter_pills(
            "Status", sorted(scored["pricing_status"].unique()), "explorer_status"
        )
        left, right = st.columns(2)
        with left:
            minimum_pd, maximum_pd = st.slider(
                "PD range", 0.0, 1.0, (0.0, 1.0), 0.001, format="%.3f"
            )
        with right:
            completeness = st.segmented_control(
                "Completeness",
                ["All loans", "Comparable only", "Missing employment"],
                default="All loans",
                key="explorer_completeness",
            )

    filtered = scored.loc[
        scored["risk_tier"].isin(tiers)
        & scored["pricing_status"].isin(statuses)
        & scored["pd_score"].between(minimum_pd, maximum_pd)
    ]
    if completeness == "Comparable only":
        filtered = filtered.loc[filtered["comparable"]]
    elif completeness == "Missing employment":
        filtered = filtered.loc[filtered["employment_type"].eq(ui.NOT_DISCLOSED)]

    with st.container(horizontal=True):
        st.metric("Loans shown", ui.count(len(filtered)), border=True)
        st.metric(
            "Share of portfolio",
            ui.percent(len(filtered) / len(scored), 1) if len(scored) else "—",
            border=True,
        )
        st.metric(
            "Employment not disclosed",
            ui.count(filtered["employment_type"].eq(ui.NOT_DISCLOSED).sum()),
            border=True,
        )
        st.metric(
            "No comparable rate",
            ui.count((~filtered["comparable"]).sum()),
            border=True,
        )

    ui.table(
        filtered.drop(columns=["comparable"]),
        column_config=LOAN_COLUMNS,
        height=460,
    )
    st.caption(
        f"Empty cells are shown as {ui.MISSING_PLACEHOLDER}. Undisclosed employment is "
        f"labelled '{ui.NOT_DISCLOSED}' so it is never mistaken for a category."
    )
    st.download_button(
        "Download filtered loans",
        filtered.drop(columns=["comparable"]).to_csv(index=False).encode("utf-8"),
        file_name="filtered_scored_loans.csv",
        mime="text/csv",
        icon=":material/download:",
    )


PAGES = {
    "Overview": [
        st.Page(
            executive_overview,
            title="Executive overview",
            icon=":material/dashboard:",
            default=True,
        )
    ],
    "Data": [
        st.Page(data_quality, title="Data quality", icon=":material/fact_check:"),
        st.Page(missing_data, title="Missing data", icon=":material/rule:"),
    ],
    "Model": [
        st.Page(
            model_performance, title="Model performance", icon=":material/query_stats:"
        ),
        st.Page(risk_tiers, title="Risk tiers", icon=":material/stacked_bar_chart:"),
    ],
    "Pricing": [
        st.Page(
            pricing_benchmark,
            title="Pricing benchmark",
            icon=":material/price_change:",
        ),
        st.Page(loan_explorer, title="Loan explorer", icon=":material/table_rows:"),
    ],
    "Monitoring": [
        st.Page(fairness_audit, title="Fairness audit", icon=":material/balance:"),
        st.Page(
            borrower_simulator,
            title="Borrower simulator",
            icon=":material/calculate:",
        ),
    ],
}

navigation = st.navigation(PAGES, expanded=True)

with st.sidebar:
    st.caption(
        "Relative risk pricing. No profitability assumptions are used, and every "
        "recommended rate needs credit-policy review."
    )

navigation.run()

# Risk Based Loan Pricing Engine

An end-to-end Python and Streamlit prototype for loan-risk modeling and relative rate benchmarking. It validates relational data in SQLite, builds a point-in-time modeling population, trains and calibrates a probability-of-default model, assigns risk tiers, audits missingness, and presents the results in an interactive dashboard.

> **Demo data:** The bundled loan records are synthetic demonstration data, not real borrower records. This is a development prototype, not a lending decision system.

## Dashboard preview

![Executive overview showing portfolio, default, and model metrics](docs/images/dashboard-overview.png)

![Missing-data dashboard showing completeness and informative-missingness diagnostics](docs/images/dashboard-missing-data.png)

## Results at a glance

Metrics from the bundled demonstration run:

| Eligible loans | Observed defaults | Test AUC | Gini | Field completeness |
| ---: | ---: | ---: | ---: | ---: |
| 37,491 | 1,117 | 0.661 | 0.322 | 85.0% |

The target is a point-in-time 91+ days-past-due flag, not a fully observed 6- or 12-month default outcome. The pricing output is a relative benchmark, not a profit-optimal rate recommendation. See the [model card](docs/MODEL_CARD.md) for scope and limitations.

## What this project demonstrates

- Relational data validation and explicit SQLite schema constraints.
- Point-in-time feature controls, borrower-level train/test separation, model comparison, and probability calibration.
- Risk-tier assignment and a relative rate benchmark with zero-rate contracts reviewed separately.
- Missing-data completeness grading, informative-missingness tests, and post-model group monitoring.
- An interactive dashboard with model diagnostics, a borrower simulator, and a scored-loan explorer.

**Stack:** Python, pandas, scikit-learn, SQLite, Streamlit.

## Why the workflow uses this order

1. **Load raw data before modeling.** The source tables are relational and must be validated before joins are trusted.
2. **Create explicit keys and foreign keys.** This prevents silent row multiplication and orphan loan records.
3. **Apply a maturity window.** The target is exactly a 91+ days-past-due snapshot. April to June loans contain no defaults because they are too recent, so using them as ordinary non-defaults would bias the model.
4. **Use only the permitted six features.** Post-origination fields, actual interest rate, region, protected fields, and behavior outcomes are excluded from the model.
5. **Split by borrower.** Repeat borrowers cannot appear in both development and test samples.
6. **Calibrate PD.** Risk ranking alone is not enough when the probability feeds pricing tiers.
   When logistic regression is within 0.01 AUC of the strongest challenger, the pipeline keeps
   logistic regression for interpretability and lower model risk.
7. **Create relative pricing.** The supplied data has no cost of funds, LGD, servicing cost, capital charge, or profit target. The output is therefore a rank-based benchmark, not a claim of profit-optimal pricing.
8. **Audit groups after scoring.** Region and employment are monitoring fields only and never model inputs.

## Important data findings handled by the code

- The source contains 97,429 loan rows and one row without a loan identifier.
- Only 89,980 loans have repayment outcomes.
- There are 1,117 defaults, and all occur in January to March originations.
- The default flag is equivalent to `days_past_due >= 91`.
- Approximately half of Consumer Goods contracts have a zero interest rate. They are kept in a separate review category.
- DBR contains missing, negative, and very large values. Values outside 0 to 100 are treated as missing; no unsupported unit conversion is invented.
- Bureau scores dated after application are suppressed.
- Only product segments with enough observed defaults are eligible for development. In the supplied file this limits validated model scope to Consumer Goods.

## Project structure

```text
.streamlit/config.toml       Dashboard theme: colours, fonts, and chart palette
dashboard/app.py             Streamlit dashboard and borrower simulator
dashboard/ui.py              Chart builders, status palettes, and table formatting
docs/SOLUTION_GUIDE_AR.md    Arabic ordered implementation guide and rationale
docs/MODEL_CARD.md           Scope, performance, governance, and restrictions
sql/schema.sql               Explicit relational schema and model view
src/loan_pricing/database.py Excel ingestion and SQLite validation
src/loan_pricing/dataset.py  Maturity rules and permitted feature cleaning
src/loan_pricing/modeling.py Grouped split, model comparison, calibration, metrics
src/loan_pricing/pricing.py  Relative rate card and pricing-gap classification
src/loan_pricing/fairness.py Post-model group monitoring
src/loan_pricing/missing_data.py Completeness policy and informative-missingness test
src/loan_pricing/pipeline.py End-to-end orchestration
scripts/refresh_missing_data_reports.py Rebuild completeness reports without the workbook
tests/                       Business-rule regression tests
outputs/                     Generated model, pricing, quality, and audit results
artifacts/                   Serialized model and rate card
database/                    Generated SQLite database
```

## Setup

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Windows CMD:

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Run the pipeline

Place the supplied workbook in `data/raw/`, then run:

```cmd
python scripts\run_pipeline.py --input "data\raw\Loan_Pricing_Relational_2026H1.xlsx"
```

The pipeline recreates `database/loan_pricing.db`, trains the model, and writes all dashboard outputs.

## Run tests

```cmd
python -m unittest discover -s tests -v
```

## Run the dashboard

```cmd
streamlit run dashboard\app.py
```

The dashboard requires Streamlit 1.63 or newer. If the environment was created before
this bump, re-run `pip install -r requirements.txt`, and restart the app after any
change to `.streamlit/config.toml`.

The dashboard contains:

- Executive overview
- Data-quality review
- Missing-data completeness report and informative-missingness test
- Model comparison, ROC, Gini, precision-recall, Brier score, and calibration
- Risk-tier analysis
- Relative pricing benchmark
- Region and employment monitoring
- Interactive borrower simulator
- Filterable scored-loan explorer with CSV download

Colours, fonts, and the chart palette live in `.streamlit/config.toml` rather than in CSS
inside the app, so the theme applies to every widget, table, and chart and follows the
reader's light or dark preference. The chart palette was checked for colour-vision
separation and contrast against both surfaces. Status colours (risk tier, pricing status,
data quality) are reserved for state, always carry a visible label, and are never reused
as a series colour.

## How missing values are handled

Empty cells are treated as a reportable condition, not as something to fill in quietly.

- `missing_data_report.csv` grades every reviewed column: how many rows are empty, whether
  the gap is a data gap or empty by design, and the exact treatment the pipeline applies.
- `missingness_diagnostics.csv` compares the observed default rate of populated rows
  against empty rows with a two-proportion test. A material difference means the absence
  itself carries risk information, so the value must not be imputed without also flagging
  that it was missing.
- Numeric model features are median-imputed **with a missing indicator**, so the model
  keeps the fact that a value was absent. `income_band` is imputed with the most frequent
  training band.
- `pricing_gap_pp` is left empty on purpose when a contract has no positive rate to compare
  against, and is excluded from every gap average. Filling it with zero would understate
  the reported gap.
- Monitoring attributes such as `region` and `employment_type` are audited as an explicit
  `Missing` group and are never used as model inputs, so an empty value cannot change a
  PD score.
- In the dashboard, empty cells render as an em dash, undisclosed employment is labelled
  rather than left blank, and the loan explorer can filter to exactly the rows with gaps.

Both reports are written by every full pipeline run. To rebuild them from the database that
is already on disk, without the source workbook:

```cmd
python scripts\refresh_missing_data_reports.py
```

## Relative pricing definition

The rate card is fitted only on positive-rate contracts in the training split. Within each sufficiently large product and term cohort, it maps a borrower's PD percentile to the same percentile of the observed interest-rate distribution. The mapping is monotonic by construction and does not use the test loan's actual rate.

`pricing_gap_pp = actual_interest_rate - recommended_rate`

- Positive gap above the configured tolerance: relatively over-priced.
- Negative gap below the tolerance: relatively under-priced.
- Within tolerance: aligned.
- Zero rate: separate review, because promotional status is unknown.

## Governance limitations

This is a development prototype. Production approval requires a confirmed observation date, a defined 6- or 12-month default performance window, dated borrower features, confirmation of the DBR unit, identification of promotional zero-rate contracts, and protected attributes collected under an approved fairness-audit process. The engine does not estimate profitability.

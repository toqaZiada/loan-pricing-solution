# Model Card

## Intended use

Prototype ranking of default risk for Consumer Goods loans, followed by a relative interest-rate benchmark. It supports analysis and review; it does not approve loans or calculate profitable prices.

## Development population

- Observation cutoff inferred from the latest disbursement: 2026-06-29
- Latest eligible disbursement under the 90-day rule: 2026-03-31
- Eligible product: Consumers Goods
- Eligible loans: 37,491
- Observed defaults: 1,117
- Observed default rate: 2.98%

## Permitted features

- credit_score
- dbr
- income_band
- loan_term_months
- prior_contracts
- iscore

The pipeline contains an explicit allowlist. Actual interest rate, protected attributes, region, post-origination performance fields, and behavior outcomes are excluded.

## Model selection

The development workflow compares a prior-only dummy model, logistic regression, and random forest. Logistic regression is selected when it is within 0.01 validation AUC of the strongest challenger. Probabilities are calibrated with a separate validation split.

## Test performance

| Metric | Value |
|---|---:|
| ROC AUC | 0.6610 |
| Gini | 0.3220 |
| Average precision | 0.0737 |
| Brier score | 0.0284 |
| Log loss | 0.1277 |

## Restrictions

- Do not interpret the relative recommended rate as a profit-optimal rate.
- Do not apply the model to unsupported loan products without new outcome evidence.
- Do not treat April to June loans as confirmed non-defaults under the supplied snapshot.
- Do not infer that fairness is proven for protected groups absent from the dataset.
- Do not use the model in production without independent validation, monitoring, and policy approval.


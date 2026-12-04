from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import Settings
from .constants import CATEGORICAL_FEATURES, MODEL_FEATURES, NUMERIC_FEATURES


def _logit(probabilities: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(values / (1 - values)).reshape(-1, 1)


@dataclass
class CalibratedProbabilityModel:
    estimator: Pipeline
    calibrator: LogisticRegression

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        raw = self.estimator.predict_proba(frame)[:, 1]
        calibrated = self.calibrator.predict_proba(_logit(raw))[:, 1]
        return np.column_stack([1 - calibrated, calibrated])


def _preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def _candidate_models(settings: Settings) -> dict[str, Pipeline]:
    return {
        "Dummy prior": Pipeline(
            [
                ("preprocessor", _preprocessor()),
                ("model", DummyClassifier(strategy="prior")),
            ]
        ),
        "Logistic regression": Pipeline(
            [
                ("preprocessor", _preprocessor()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2_000,
                        solver="lbfgs",
                        random_state=settings.random_state,
                    ),
                ),
            ]
        ),
        "Random forest": Pipeline(
            [
                ("preprocessor", _preprocessor()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=250,
                        max_depth=9,
                        min_samples_leaf=40,
                        class_weight="balanced_subsample",
                        random_state=settings.random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def _grouped_split(
    target: pd.Series, groups: pd.Series, settings: Settings
) -> dict[str, np.ndarray]:
    outer = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=settings.random_state
    )
    train_validation, test = next(outer.split(np.zeros(len(target)), target, groups))

    inner_target = target.iloc[train_validation].reset_index(drop=True)
    inner_groups = groups.iloc[train_validation].reset_index(drop=True)
    inner = StratifiedGroupKFold(
        n_splits=4, shuffle=True, random_state=settings.random_state + 1
    )
    train_relative, validation_relative = next(
        inner.split(np.zeros(len(inner_target)), inner_target, inner_groups)
    )
    return {
        "train": train_validation[train_relative],
        "validation": train_validation[validation_relative],
        "test": test,
    }


def _classification_metrics(target: pd.Series, probabilities: np.ndarray) -> dict[str, float]:
    auc = roc_auc_score(target, probabilities)
    return {
        "roc_auc": float(auc),
        "gini": float(2 * auc - 1),
        "average_precision": float(average_precision_score(target, probabilities)),
        "brier_score": float(brier_score_loss(target, probabilities)),
        "log_loss": float(log_loss(target, probabilities, labels=[0, 1])),
    }


def assign_risk_tier(
    probabilities: np.ndarray | pd.Series, low_cutoff: float, high_cutoff: float
) -> pd.Categorical:
    values = np.asarray(probabilities, dtype=float)
    labels = np.where(
        values < low_cutoff,
        "Low",
        np.where(values < high_cutoff, "Medium", "High"),
    )
    return pd.Categorical(labels, categories=["Low", "Medium", "High"], ordered=True)


def train_pd_model(frame: pd.DataFrame, settings: Settings) -> dict[str, object]:
    features = frame.loc[:, MODEL_FEATURES]
    target = frame["default_flag"].astype(int)
    groups = frame["cust_id"].astype(str)
    split_indices = _grouped_split(target, groups, settings)

    split_labels = np.full(len(frame), "", dtype=object)
    for split_name, indices in split_indices.items():
        split_labels[indices] = split_name

    comparison_rows: list[dict[str, object]] = []
    fitted: dict[str, Pipeline] = {}
    for name, estimator in _candidate_models(settings).items():
        estimator.fit(features.iloc[split_indices["train"]], target.iloc[split_indices["train"]])
        fitted[name] = estimator
        validation_probabilities = estimator.predict_proba(
            features.iloc[split_indices["validation"]]
        )[:, 1]
        validation_metrics = _classification_metrics(
            target.iloc[split_indices["validation"]], validation_probabilities
        )
        comparison_rows.append(
            {
                "model": name,
                **{f"validation_{key}": value for key, value in validation_metrics.items()},
            }
        )

    comparison = pd.DataFrame(comparison_rows)
    eligible_comparison = comparison.loc[comparison["model"] != "Dummy prior"]
    best_auc = float(eligible_comparison["validation_roc_auc"].max())
    logistic_auc = float(
        eligible_comparison.loc[
            eligible_comparison["model"] == "Logistic regression", "validation_roc_auc"
        ].iloc[0]
    )
    selected_name = (
        "Logistic regression"
        if best_auc - logistic_auc <= settings.parsimony_auc_tolerance
        else str(
            eligible_comparison.sort_values("validation_roc_auc", ascending=False).iloc[0][
                "model"
            ]
        )
    )
    selected_estimator = fitted[selected_name]

    validation_raw = selected_estimator.predict_proba(
        features.iloc[split_indices["validation"]]
    )[:, 1]
    calibrator = LogisticRegression(C=1_000_000, solver="lbfgs")
    calibrator.fit(
        _logit(validation_raw), target.iloc[split_indices["validation"]]
    )
    calibrated_model = CalibratedProbabilityModel(selected_estimator, calibrator)

    test_probabilities = calibrated_model.predict_proba(
        features.iloc[split_indices["test"]]
    )[:, 1]
    test_target = target.iloc[split_indices["test"]]
    metrics = _classification_metrics(test_target, test_probabilities)

    validation_probabilities = calibrated_model.predict_proba(
        features.iloc[split_indices["validation"]]
    )[:, 1]
    low_cutoff = float(np.quantile(validation_probabilities, settings.low_risk_quantile))
    high_cutoff = float(np.quantile(validation_probabilities, settings.high_risk_quantile))
    if not low_cutoff < high_cutoff:
        raise RuntimeError("Risk-tier thresholds are not distinct.")

    all_probabilities = calibrated_model.predict_proba(features)[:, 1]
    scored = frame.copy()
    scored["data_split"] = split_labels
    scored["pd_score"] = all_probabilities
    scored["risk_tier"] = assign_risk_tier(
        all_probabilities, low_cutoff, high_cutoff
    )

    fpr, tpr, thresholds = roc_curve(test_target, test_probabilities)
    roc_data = pd.DataFrame(
        {"false_positive_rate": fpr, "true_positive_rate": tpr, "threshold": thresholds}
    )
    calibration_source = pd.DataFrame(
        {"actual": test_target.to_numpy(), "predicted": test_probabilities}
    )
    calibration_source["bin"] = pd.qcut(
        calibration_source["predicted"], q=10, duplicates="drop"
    )
    calibration = (
        calibration_source.groupby("bin", observed=True)
        .agg(
            loans=("actual", "size"),
            actual_default_rate=("actual", "mean"),
            average_predicted_pd=("predicted", "mean"),
        )
        .reset_index(drop=True)
    )
    calibration["decile"] = np.arange(1, len(calibration) + 1)
    calibration["calibration_gap"] = (
        calibration["average_predicted_pd"] - calibration["actual_default_rate"]
    )

    split_summary = (
        scored.groupby("data_split", observed=True)["default_flag"]
        .agg(rows="size", defaults="sum", default_rate="mean")
        .reset_index()
    )
    transformed_names = selected_estimator.named_steps[
        "preprocessor"
    ].get_feature_names_out()
    fitted_model = selected_estimator.named_steps["model"]
    if hasattr(fitted_model, "coef_"):
        signed_importance = fitted_model.coef_[0]
        importance = np.abs(signed_importance)
    else:
        importance = fitted_model.feature_importances_
        signed_importance = importance
    feature_importance = pd.DataFrame(
        {
            "feature": transformed_names,
            "importance": importance,
            "signed_effect": signed_importance,
        }
    ).sort_values("importance", ascending=False)
    return {
        "model": calibrated_model,
        "selected_model": selected_name,
        "model_comparison": comparison,
        "test_metrics": metrics,
        "risk_thresholds": {"low_to_medium": low_cutoff, "medium_to_high": high_cutoff},
        "scored": scored,
        "roc_curve": roc_data,
        "calibration": calibration,
        "split_summary": split_summary,
        "feature_importance": feature_importance,
    }

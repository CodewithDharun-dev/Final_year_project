"""Fold-local fitting and chronological model selection for the training CLI."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from .config import PipelineConfig
from .feature_selection import (
    build_baseline_model,
    rank_training_sample,
    run_feature_selection,
)
from .models import _suggest_params, build_model, fit_estimator, normalise_storage
from .preprocessing import (
    apply_resampling,
    fit_preprocessor,
    split_by_time,
    time_series_folds,
    transform_period,
)


def period_summary(rows: pd.DataFrame, config: PipelineConfig) -> dict:
    times = rows[config.time_columns[0]]
    y = rows[config.target_column]
    return {
        "rows": len(rows),
        "time_min": float(times.min()),
        "time_max": float(times.max()),
        "prevalence": float(y.mean()),
    }


@dataclass
class Window:
    X: pd.DataFrame
    y: pd.Series
    X_stop: pd.DataFrame | None
    y_stop: pd.Series | None
    state: dict
    features: list[str]
    fit_times: pd.Series

    def transform(self, rows: pd.DataFrame, config: PipelineConfig) -> pd.DataFrame:
        return transform_period(
            rows.drop(columns=[config.target_column], errors="ignore"),
            self.state,
            config,
        )[self.features]


def prepare_window(
    rows: pd.DataFrame, config: PipelineConfig, output: Path | None = None
) -> Window:
    """Fit transforms and select features before exposing the early-stopping tail."""
    fit = rows.reset_index(drop=True)
    stop = None
    if config.early_stopping and config.early_stopping_fraction and len(rows) >= 100:
        fit, stop = split_by_time(
            rows,
            time_column=config.time_columns[0],
            validation_fraction=config.early_stopping_fraction,
        )
    y = fit[config.target_column]
    if y.nunique() != 2:
        raise ValueError(
            "a gradient-fitting window needs both fraud and genuine transactions"
        )
    X, state = fit_preprocessor(fit, config)
    features = list(X.columns)
    if config.run_shap_selection:
        if output is None:
            baseline = build_baseline_model(
                config.baseline_n_estimators, config.random_state, config.n_jobs
            )
            baseline.fit(X, y)
            ranking, _, _ = rank_training_sample(
                baseline, X, config.shap_sample_size, config.random_state
            )
            features = ranking.index[: config.top_n_features].tolist()
        else:
            result = run_feature_selection(
                X,
                y,
                top_n=config.top_n_features,
                n_estimators=config.baseline_n_estimators,
                shap_sample_size=config.shap_sample_size,
                random_state=config.random_state,
                n_jobs=config.n_jobs,
                output_dir=output,
            )
            features = result.selected_features
    window = Window(
        X[features], y, None, None, state, features, fit[config.time_columns[0]]
    )
    if stop is not None and stop[config.target_column].nunique() < 2:
        logging.getLogger(__name__).warning(
            "Skipping early stopping on a single-class tail"
        )
    elif stop is not None:
        window.X_stop = window.transform(stop, config)
        window.y_stop = stop[config.target_column]
    return window


def fit_base(window: Window, name: str, params: dict, config: PipelineConfig) -> Any:
    X, y = apply_resampling(
        window.X,
        window.y,
        strategy=config.resample_strategy,
        ratio=config.resample_ratio,
        k_neighbors=config.resample_k_neighbors,
        random_state=config.resample_random_state,
    )
    model = build_model(
        name,
        y_train=y,
        overrides=params,
        random_state=config.random_state,
        n_jobs=config.n_jobs,
    )
    return fit_estimator(
        model,
        X,
        y,
        X_stop=window.X_stop,
        y_stop=window.y_stop,
        early_stopping_rounds=config.early_stopping_rounds,
    )


def rolling_windows(rows: pd.DataFrame, count: int, config: PipelineConfig):
    # Reserve roughly half the timestamps for initial fitting. This also leaves
    # a separate prefix for tuning before the first model-selection prediction.
    if count < 2:
        raise ValueError("rolling model evaluation needs at least two folds")
    return time_series_folds(
        len(rows),
        time_values=rows[config.time_columns[0]],
        n_splits=count,
        validation_fraction=0.5 / count,
    )


def tune_prefix(rows: pd.DataFrame, config: PipelineConfig) -> tuple[dict, list]:
    """Tune on rolling folds strictly preceding all model-comparison windows."""
    import optuna

    prepared = []
    boundaries = []
    for train, valid in rolling_windows(rows, config.n_time_folds, config):
        earlier, later = rows.iloc[train], rows.iloc[valid]
        eligible = later[config.target_column].nunique() == 2
        boundaries.append(
            {
                "train": period_summary(earlier, config),
                "validation": period_summary(later, config),
                "scored": eligible,
            }
        )
        if eligible:
            window = prepare_window(earlier, config)
            prepared.append(
                (window, window.transform(later, config), later[config.target_column])
            )
    if not prepared:
        raise ValueError("no tuning fold contains both classes in validation")
    params = {}
    for name in config.train_models:

        def objective(trial, model_name=name):
            candidate = _suggest_params(trial, model_name)
            scores = []
            for window, X, y in prepared:
                model = fit_base(window, model_name, candidate, config)
                scores.append(average_precision_score(y, model.predict_proba(X)[:, 1]))
            return float(np.mean(scores))

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=config.random_state),
            storage=normalise_storage(config.reports_dir / "optuna_studies.db"),
        )
        study.set_user_attr("model", name)
        study.optimize(
            objective,
            n_trials=config.tuning_trials,
            timeout=config.tuning_timeout_seconds,
        )
        params[name] = study.best_params
    return params, boundaries


def compare_candidates(dev: pd.DataFrame, config: PipelineConfig):
    """Score candidates on the same rows. Fit each meta-model on earlier OOF rows."""
    stacking = config.stacking and len(config.train_models) >= 2
    count = config.stacking_n_splits if stacking else config.n_time_folds
    splits = rolling_windows(dev, count, config)
    params, tuning_windows = (
        tune_prefix(dev.iloc[splits[0][0]], config) if config.tune else ({}, [])
    )
    predictions = []
    labels = []
    scores = []
    for train, valid in splits:
        prefix, later = dev.iloc[train], dev.iloc[valid]
        window = prepare_window(prefix, config)
        X = window.transform(later, config)
        y = later[config.target_column]
        base = pd.DataFrame(
            {
                name: fit_base(
                    window, name, params.get(name, {}), config
                ).predict_proba(X)[:, 1]
                for name in config.train_models
            }
        )
        base.index = y.index
        candidates = base.copy()
        if stacking and labels and pd.concat(labels).nunique() == 2:
            meta = LogisticRegression(
                C=config.stacking_meta_c,
                max_iter=2000,
                random_state=config.random_state,
            )
            meta.fit(pd.concat(predictions), pd.concat(labels))
            candidates["stacking"] = meta.predict_proba(base)[:, 1]
        comparable = (not stacking or "stacking" in candidates) and y.nunique() == 2
        scores.append(
            {
                "train": period_summary(prefix, config),
                "validation": period_summary(later, config),
                "gradient_fit": {
                    "rows": len(window.y),
                    "time_min": float(window.fit_times.min()),
                    "time_max": float(window.fit_times.max()),
                    "prevalence": float(window.y.mean()),
                },
                "selected_features": window.features,
                "average_precision": {
                    name: float(average_precision_score(y, candidates[name]))
                    for name in candidates
                }
                if comparable
                else {},
            }
        )
        predictions.append(base)
        labels.append(y)
    matched = [
        fold["average_precision"] for fold in scores if fold["average_precision"]
    ]
    if not matched:
        raise ValueError(
            "no comparable fold with both classes; use more development history"
        )
    means = {
        name: float(np.mean([fold[name] for fold in matched])) for name in matched[0]
    }
    audit = {
        "period": "development",
        "metric": "mean_fold_average_precision",
        "scores": means,
        "n_folds": len(splits),
        "comparison_folds": len(matched),
        "folds": scores,
        "tuning_folds": tuning_windows,
    }
    return (
        max(means, key=means.get),
        params,
        audit,
        pd.concat(predictions),
    )

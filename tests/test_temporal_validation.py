"""Temporal invariants for preprocessing, model selection and final reporting."""

import json

import numpy as np
import pandas as pd
import pytest

from main import build_parser, run_pipeline
from src.config import PipelineConfig
from src.evaluation import evaluate_predictions, optimise_threshold
from src.preprocessing import encode_categoricals, split_by_time, time_series_folds
from src.temporal import compare_candidates


def test_timestamp_groups_stay_together_and_cover_final_block():
    times = np.repeat(np.arange(8), 3)
    frame = pd.DataFrame({"t": times})
    train, test = split_by_time(frame, time_column="t", validation_fraction=0.3)
    assert train.t.max() < test.t.min()
    folds = time_series_folds(len(times), n_splits=3, time_values=times)
    assert len(folds) == 3
    for train_idx, holdout_idx in folds:
        assert times[train_idx].max() < times[holdout_idx].min()
    assert times[folds[-1][1]].max() == times.max()
    with pytest.raises(ValueError, match="distinct timestamps"):
        time_series_folds(len(times), n_splits=8, time_values=times)


def test_target_prefix_and_last_tied_block():
    X = pd.DataFrame({"cat": ["a"] * 12, "time": np.repeat(range(6), 2)})
    y = pd.Series([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])

    def encode(labels):
        return encode_categoricals(
            X,
            X.iloc[:0],
            time_column="time",
            target_column="label",
            strategy="target",
            target=labels,
            target_folds=3,
        )[0]["cat"]

    original = encode(y)
    for cut in range(len(y)):
        changed = y.copy()
        changed.iloc[cut:] = 1 - changed.iloc[cut:]
        pd.testing.assert_series_equal(original.iloc[:cut], encode(changed).iloc[:cut])
    np.testing.assert_allclose(original.iloc[:2], 0.5)
    for time in range(1, 6):
        np.testing.assert_allclose(original[X.time == time], y[X.time < time].mean())


@pytest.mark.parametrize(
    ("labels", "recall", "expected_alerts"), [([1, 1], 1, 2), ([0, 0], 0, 0)]
)
def test_single_class_threshold_counts(labels, recall, expected_alerts):
    result = optimise_threshold(labels, [0.7, 1.0], target_recall=recall)
    assert result.cost == 0
    assert result.recall == recall and result.f1 == recall
    assert result.true_positives + result.false_positives == expected_alerts


def test_later_features_and_labels_preserve_earlier_oof_predictions(synthetic_frame):
    cfg = PipelineConfig(
        train_models=("xgboost",),
        stacking=False,
        n_time_folds=3,
        encoding_strategy="target",
        n_jobs=1,
        baseline_n_estimators=6,
        top_n_features=4,
    )
    _, _, audit, predictions = compare_candidates(synthetic_frame, cfg)
    changed = synthetic_frame.copy()
    end = audit["folds"][0]["validation"]["time_max"]
    later = changed.TransactionDT > end
    changed.loc[later, "TransactionAmt"] = 1e6
    # A malformed future CSV token can promote even earlier numeric rows to strings.
    changed["V12"] = changed["V12"].astype("string")
    changed.loc[later, "V12"] = "unknown"
    changed.loc[later, "ProductCD"] = "future_only"
    changed.loc[later, "isFraud"] = 1 - changed.loc[later, "isFraud"]
    _, _, new_audit, new_predictions = compare_candidates(changed, cfg)
    first = audit["folds"][0]
    assert first == new_audit["folds"][0]
    count = first["validation"]["rows"]
    pd.testing.assert_frame_equal(
        predictions.iloc[:count], new_predictions.iloc[:count]
    )


def test_final_labels_cannot_change_training_decisions(tmp_path, synthetic_frame):
    args = build_parser().parse_args([])
    decisions = []
    costs = []
    for name in ("original", "changed"):
        root = tmp_path / name
        cfg = PipelineConfig(
            project_root=str(root),
            data_path=str(root / "data/raw"),
            tune=True,
            tuning_trials=1,
            n_time_folds=2,
            stacking_n_splits=2,
            train_models=("xgboost", "lightgbm"),
            baseline_n_estimators=8,
            top_n_features=5,
            n_jobs=1,
            explain=False,
        )
        cfg.ensure_directories()
        data = synthetic_frame.copy()
        if name == "changed":
            data.loc[data.index[-160:], "isFraud"] = (
                1 - data.loc[data.index[-160:], "isFraud"]
            )
        data.to_csv(cfg.raw_dir / "train_transaction.csv", index=False)
        result = run_pipeline(cfg, args)
        manifest = json.loads((cfg.reports_dir / "run_manifest.json").read_text())
        periods = manifest["periods"]
        assert periods["development"]["time_max"] < periods["calibration"]["time_min"]
        assert periods["calibration"]["time_max"] < periods["final_test"]["time_min"]
        assert periods["final_test"]["rows"] == 160
        audit = result.fold_scores
        assert (
            audit["tuning_folds"][-1]["validation"]["time_max"]
            < audit["folds"][0]["validation"]["time_min"]
        )
        decisions.append(
            (
                result.processed.feature_names,
                manifest["best_model"],
                manifest["tuned_parameters"],
                manifest["thresholds_from_calibration"],
                audit,
            )
        )
        report = result.reports[manifest["best_model"]]
        assert report.extras["period"] == "final_test"
        costs.append(report.cost_optimal)
    assert decisions[0] == decisions[1]
    assert costs[0] != costs[1]


def test_frozen_threshold_all_negative_test_period(monkeypatch):
    def reject_test_optimisation(*args, **kwargs):
        pytest.fail("evaluation attempted to optimise a frozen threshold")

    monkeypatch.setattr("src.evaluation.optimise_threshold", reject_test_optimisation)
    report = evaluate_predictions(
        [0, 0],
        [0.3, 0.8],
        decision_threshold=0.2,
        evaluation_period="final_test",
        make_figures=False,
    )
    assert report.extras["alerts"] == 2
    assert report.cost_optimal == 2 * report.friction_cost
    assert report.extras["cost_per_1000"] == 1000 * report.friction_cost
    assert report.to_dict()["metrics_at_optimal"]["roc_auc"] is None

"""Exercise the training CLI with its default modeling stages."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd


def test_default_cli_produces_training_artifacts(
    synthetic_frame: pd.DataFrame, tmp_path: Path
) -> None:
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    synthetic_frame.to_csv(raw_dir / "train_transaction.csv", index=False)
    main = Path(__file__).resolve().parents[1] / "main.py"
    result = subprocess.run(
        [sys.executable, str(main), "--n_jobs", "1"],
        cwd=tmp_path,
        env={**os.environ, "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(tmp_path / "mpl")},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    outputs = tmp_path / "outputs"
    reports = outputs / "reports"
    manifest = json.loads((reports / "run_manifest.json").read_text())
    evaluation = json.loads((reports / "evaluation_report.json").read_text())
    selection = json.loads((outputs / "selected_features.json").read_text())
    ranking = pd.read_csv(outputs / "shap_feature_ranking.csv")
    features = selection["selected_features"]
    assert features and ranking["feature"].tolist()[: len(features)] == features
    assert manifest["n_features_used"] == len(features)
    assert manifest["n_valid_rows"] == len(synthetic_frame) // 5
    assert set(evaluation) == {"xgboost", "lightgbm", "catboost", "stacking"}
    assert manifest["best_model"] in evaluation
    for name in evaluation:
        assert (outputs / "models" / f"{name}.joblib").stat().st_size > 0

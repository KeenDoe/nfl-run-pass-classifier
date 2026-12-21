import json
import shutil
import subprocess
from pathlib import Path

import pytest

from src.predict_export import explain_prediction, predict_pass_probability

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "docs" / "model_data.json"
PREDICT_JS = ROOT / "docs" / "predict.js"


@pytest.fixture(scope="module")
def exported_model():
    if not MODEL_PATH.exists():
        pytest.skip("docs/model_data.json is created by the training pipeline")
    return json.loads(MODEL_PATH.read_text(encoding="utf-8"))


def test_exported_python_replica_matches_sklearn_samples(exported_model):
    samples = exported_model["parity_samples"]
    assert samples, "export must include real sklearn parity samples"
    for sample in samples:
        replica = predict_pass_probability(sample["features"], exported_model)
        assert replica == pytest.approx(sample["pass_probability"], abs=1e-9)
        assert 0.0 <= replica <= 1.0


def test_exported_predictions_stay_in_unit_interval(exported_model):
    explanation = explain_prediction(exported_model["parity_samples"][0]["features"], exported_model)
    assert 0.0 <= explanation["pass_probability"] <= 1.0
    assert explanation["predicted_call"] in {"run", "pass"}
    assert explanation["top_factors"]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is required for JS parity")
def test_javascript_demo_matches_python_export(exported_model):
    script = f"""
    const fs = require('fs');
    const api = require({json.dumps(str(PREDICT_JS))});
    const model = JSON.parse(fs.readFileSync({json.dumps(str(MODEL_PATH))}, 'utf8'));
    const out = model.parity_samples.map(sample => api.predictPassProbability(sample.features, model));
    process.stdout.write(JSON.stringify(out));
    """
    result = subprocess.run(
        ["node", "-e", script],
        check=True,
        capture_output=True,
        text=True,
    )
    js_probs = json.loads(result.stdout)
    assert len(js_probs) == len(exported_model["parity_samples"])
    for js_prob, sample in zip(js_probs, exported_model["parity_samples"]):
        py_prob = predict_pass_probability(sample["features"], exported_model)
        assert js_prob == pytest.approx(py_prob, abs=1e-9)
        assert js_prob == pytest.approx(sample["pass_probability"], abs=1e-9)


def test_metrics_report_contains_real_held_out_scores():
    metrics_path = ROOT / "reports" / "metrics.json"
    if not metrics_path.exists():
        pytest.skip("reports/metrics.json is created by the training pipeline")
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert payload["n_train"] > 1000
    assert payload["n_test"] > 1000
    assert payload["test_season"] > max(payload["train_seasons"])
    for name, row in payload["models"].items():
        assert 0.0 <= row["accuracy"] <= 1.0
        assert 0.0 <= row["roc_auc"] <= 1.0
        assert row["log_loss"] > 0.0
        assert 0.0 <= row["brier_score"] <= 1.0
        matrix = row["confusion_matrix"]["matrix"]
        assert len(matrix) == 2 and len(matrix[0]) == 2
        assert name

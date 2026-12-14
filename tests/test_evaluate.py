import pytest
import numpy as np
import pandas as pd
from unittest.mock import MagicMock
from src.evaluate import compute_metrics

def test_compute_metrics_exact():
    # Hand-computed synthetic test case
    # y_true has 3 positives, 2 negatives
    # y_pred gets:
    # - 2 true positives (indices 0, 4)
    # - 1 false positive (index 3)
    # - 1 true negative (index 2)
    # - 1 false negative (index 1)
    y_true = np.array([1, 1, 0, 0, 1])
    y_pred = np.array([1, 0, 0, 1, 1])

    # Create a mock model with predict method
    mock_model = MagicMock()
    mock_model.predict.return_model = y_pred
    mock_model.predict.return_value = y_pred

    metrics = compute_metrics(mock_model, None, y_true)

    assert abs(metrics["accuracy"] - 0.60) < 1e-6
    assert abs(metrics["precision"] - (2 / 3)) < 1e-6
    assert abs(metrics["recall"] - (2 / 3)) < 1e-6
    assert abs(metrics["f1"] - (2 / 3)) < 1e-6

def test_load_artifacts_integration(tmp_path, monkeypatch):
    import joblib
    import config
    import src.data_loader
    from src.models import run_full_pipeline
    from src.evaluate import load_artifacts

    # Create synthetic raw CSV inside a temp dir
    synthetic_csv = tmp_path / "phishing_email.csv"
    synthetic_csv.write_text(
        "body,label\n"
        "Claim your prize now at http://win.com,1\n"
        "Let me know if you can meet for lunch,0\n"
        "\"Dear customer, check your account at http://bank.com\",1\n"
        "\"Hey, can you help me with this project?\",0\n"
        "\"Get rich fast using this one weird trick! http://rich.com\",1\n"
        "Please read the attached meeting agenda.,0\n"
    )

    # Monkeypatch config paths to use the temp dir for raw CSV and output models
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    monkeypatch.setattr(config, "RAW_CSV_PATH", synthetic_csv)
    monkeypatch.setattr(config, "MODELS_DIR", models_dir)

    # Update default parameter of load_raw_data to reference our synthetic csv
    monkeypatch.setattr(src.data_loader.load_raw_data, "__defaults__", (synthetic_csv,))

    # Run pipeline to fit and save all artifacts
    results = run_full_pipeline()

    # Load artifacts and verify all expected keys are present
    artifacts = load_artifacts()

    assert "feature_pipeline" in artifacts
    assert "X_test" in artifacts
    assert "y_test" in artifacts
    for name in config.MODEL_NAMES:
        assert name in artifacts
        assert hasattr(artifacts[name], "predict")

"""
Evaluation Module for Phishing Email Detection.

This module loads trained models and the feature pipeline, computes comparative
metrics on the held-out test set, generates confusion matrices and feature importance
plots, and writes a consolidated CSV comparison report.

Note on naive_bayes: it is trained on TF-IDF-only features (see src/models.py),
so it must be evaluated against X_test_tfidf, not the full combined X_test.
"""

import sys
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score
)

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config
from src.models import TFIDF_ONLY_MODELS


def load_artifacts() -> dict:
    """
    Loads all trained classifier artifacts, the feature pipeline, and test data
    from config.MODELS_DIR. If any artifact is missing, raises FileNotFoundError.
    """
    artifacts = {}
    models_dir = config.MODELS_DIR

    required_files = {
        "feature_pipeline": models_dir / "feature_pipeline.joblib",
        "X_test": models_dir / "X_test.joblib",
        "X_test_tfidf": models_dir / "X_test_tfidf.joblib",
        "y_test": models_dir / "y_test.joblib",
        "n_tfidf_features": models_dir / "n_tfidf_features.joblib",
    }
    for model_name in config.MODEL_NAMES:
        required_files[model_name] = models_dir / f"{model_name}.joblib"

    missing = [p.name for p in required_files.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing required model artifacts: {missing}. "
            "Please run 'python src/models.py' first to train and save the models."
        )

    try:
        for key, path in required_files.items():
            artifacts[key] = joblib.load(path)
    except Exception as e:
        raise RuntimeError(f"Failed to load artifacts: {e}")

    return artifacts


def get_test_features_for_model(model_name: str, X_test, X_test_tfidf):
    """Returns the correct test feature matrix for the given model name."""
    return X_test_tfidf if model_name in TFIDF_ONLY_MODELS else X_test


def compute_metrics(model, X_test, y_test) -> dict:
    """
    Computes binary classification metrics on the test set, including ROC-AUC
    (uses predict_proba's positive-class probability).
    """
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, average='binary', pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, average='binary', pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, average='binary', pos_label=1, zero_division=0)),
    }
    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_test)[:, 1]
            if len(set(y_test)) > 1:
                metrics["roc_auc"] = float(roc_auc_score(y_test, y_proba))
            else:
                metrics["roc_auc"] = float("nan")
        except Exception:
            metrics["roc_auc"] = float("nan")
    else:
        metrics["roc_auc"] = float("nan")
    return metrics


def generate_confusion_matrix_plot(model, X_test, y_test, model_name, save_path):
    """Generates and saves a confusion matrix heatmap."""
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Benign (0)', 'Phishing (1)'],
                yticklabels=['Benign (0)', 'Phishing (1)'])
    plt.title(f"Confusion Matrix - {model_name}")
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def generate_feature_importance_plot(model, model_name, feature_pipeline, save_path):
    """
    Generates and saves a feature importance plot (top 20 features) for supported models.
    naive_bayes uses TF-IDF-only feature names (no metadata), since it's trained
    on TF-IDF-only input.
    """
    if model_name == "neural_network":
        print("Note: Feature importance plot is not available for neural_network (MLPClassifier). Skipping.")
        return

    col_trans = feature_pipeline.named_steps['features']
    tfidf_vec = col_trans.named_transformers_['tfidf_branch']
    tfidf_names = list(tfidf_vec.get_feature_names_out())

    if model_name in TFIDF_ONLY_MODELS:
        all_feature_names = tfidf_names
    else:
        all_feature_names = tfidf_names + list(config.METADATA_FEATURES)

    importances = None

    if model_name == "logistic_regression":
        coefs = model.coef_[0]
        importances = np.abs(coefs)
        title = f"Top 20 Feature Coefficients (Magnitude) - {model_name}"

    elif model_name == "random_forest":
        importances = model.feature_importances_
        title = f"Top 20 Feature Importances - {model_name}"

    elif model_name == "naive_bayes":
        # model is now a plain MultinomialNB (no wrapping Pipeline)
        log_prob = model.feature_log_prob_
        if log_prob.shape[0] == 2:
            importances = np.abs(log_prob[1] - log_prob[0])
        else:
            importances = np.abs(log_prob[0])
        title = f"Top 20 Feature Log Prob Differences - {model_name}"

    if importances is None:
        print(f"Warning: Could not retrieve feature importances for {model_name}.")
        return

    if len(importances) != len(all_feature_names):
        print(f"Warning: Mismatch between features ({len(all_feature_names)}) and importances ({len(importances)}). Adjusting.")
        min_len = min(len(importances), len(all_feature_names))
        importances = importances[:min_len]
        all_feature_names = all_feature_names[:min_len]

    indices = np.argsort(importances)[::-1][:20]
    top_importances = importances[indices]
    top_names = [all_feature_names[i] for i in indices]

    plt.figure(figsize=(10, 6))
    sns.barplot(x=top_importances, y=top_names, hue=top_names, palette='viridis', legend=False)
    plt.title(title)
    plt.xlabel('Importance / Weight')
    plt.ylabel('Feature')
    plt.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def generate_comparison_report(metrics_dict: dict) -> pd.DataFrame:
    """Creates and saves a comparison report dataframe, sorted by f1 descending."""
    df = pd.DataFrame.from_dict(metrics_dict, orient='index')
    df = df.sort_values(by='f1', ascending=False)

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.REPORTS_DIR / "model_comparison.csv", index_label="model")
    return df


if __name__ == "__main__":
    print("Running evaluation module...")
    try:
        artifacts = load_artifacts()
    except FileNotFoundError as e:
        print(f"\nInfo: {e}\n", flush=True)
        sys.exit(0)
    except Exception as e:
        print(f"Error loading artifacts: {e}", file=sys.stderr)
        sys.exit(1)

    X_test = artifacts["X_test"]
    X_test_tfidf = artifacts["X_test_tfidf"]
    y_test = artifacts["y_test"]
    feature_pipeline = artifacts["feature_pipeline"]

    metrics = {}
    for name in config.MODEL_NAMES:
        model = artifacts[name]
        X_eval = get_test_features_for_model(name, X_test, X_test_tfidf)
        print(f"\nEvaluating {name}...")

        m = compute_metrics(model, X_eval, y_test)
        metrics[name] = m
        print(f"Accuracy:  {m['accuracy']:.4f}")
        print(f"Precision: {m['precision']:.4f}")
        print(f"Recall:    {m['recall']:.4f}")
        print(f"F1 Score:  {m['f1']:.4f}")
        print(f"ROC-AUC:   {m['roc_auc']:.4f}")

        generate_confusion_matrix_plot(
            model, X_eval, y_test, name,
            config.PLOTS_DIR / f"confusion_matrix_{name}.png"
        )
        generate_feature_importance_plot(
            model, name, feature_pipeline,
            config.PLOTS_DIR / f"feature_importance_{name}.png"
        )

    print("\nGenerating comparative analysis report...")
    report_df = generate_comparison_report(metrics)
    print("\n=== MODEL COMPARISON TABLE ===")
    print(report_df.to_string())
    print("\nArtifacts and report saved successfully.")

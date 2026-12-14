"""
Models Module for Phishing Email Detection.

This module implements classifier initialization, training of multiple
models, and the orchestration of the complete training pipeline from data
splitting to saving model artifacts.

Naive Bayes note: MultinomialNB is trained on TF-IDF features ONLY (not the
combined TF-IDF+metadata matrix used by the other 3 models). This is a
deliberate design choice: MultinomialNB's underlying assumption is
count/frequency data, and forcing scaled metadata ratios into it (via a
MinMaxScaler workaround) muddies that assumption and makes it a less clean
comparison point. Since raw TF-IDF is already non-negative, no dense
conversion or additional scaling is needed for NB.
"""

import sys
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config
from src.data_loader import load_raw_data, DataLoadError
from src.features import prepare_feature_dataframe, build_feature_pipeline

# Models that are trained on TF-IDF-only features rather than the full
# TF-IDF+metadata combined matrix.
TFIDF_ONLY_MODELS = {"naive_bayes"}


def get_model_instance(model_name: str):
    """
    Returns an un-fitted scikit-learn estimator instance mapped from the given
    model name, initialized with the parameters defined in config.py.
    """
    params = config.MODEL_PARAMS.get(model_name, {})
    if model_name == "logistic_regression":
        return LogisticRegression(**params)
    elif model_name == "random_forest":
        return RandomForestClassifier(**params)
    elif model_name == "naive_bayes":
        # Plain MultinomialNB on TF-IDF-only input (already non-negative sparse).
        return MultinomialNB(**params)
    elif model_name == "neural_network":
        return MLPClassifier(**params)
    else:
        raise ValueError(f"Unknown model name: {model_name}")


def get_n_tfidf_features(feature_pipeline) -> int:
    """Returns the number of TF-IDF columns in the fitted feature_pipeline's output.
    Relies on ColumnTransformer preserving column order: tfidf_branch columns
    come first, followed by metadata_branch columns."""
    tfidf_vec = feature_pipeline.named_steps['features'].named_transformers_['tfidf_branch']
    return len(tfidf_vec.get_feature_names_out())


def train_all_models(X_train, X_train_tfidf, y_train) -> dict:
    """
    Fits all configured models. Models in TFIDF_ONLY_MODELS are trained on
    X_train_tfidf (TF-IDF columns only); everything else is trained on the
    full combined X_train (TF-IDF + metadata).
    """
    fitted_models = {}
    for name in config.MODEL_NAMES:
        print(f"Fitting model: {name}...", flush=True)
        model = get_model_instance(name)
        X_input = X_train_tfidf if name in TFIDF_ONLY_MODELS else X_train
        model.fit(X_input, y_train)
        fitted_models[name] = model
    return fitted_models


def run_full_pipeline() -> dict:
    """
    Orchestrates the entire model training process:
    1. Loads raw dataset
    2. Splits into train/test splits BEFORE feature pipeline fitting
    3. Transforms train and test independently with the feature pipeline
    4. Fits all models (naive_bayes on TF-IDF-only slice) and saves artifacts
    """
    df, report = load_raw_data()
    y = df['label']

    stratify_y = y if config.STRATIFY else None
    df_train, df_test, y_train, y_test = train_test_split(
        df, y,
        test_size=config.TEST_SIZE,
        stratify=stratify_y,
        random_state=config.RANDOM_SEED
    )

    train_feature_df = prepare_feature_dataframe(df_train)
    test_feature_df = prepare_feature_dataframe(df_test)

    feature_pipeline = build_feature_pipeline()
    X_train = feature_pipeline.fit_transform(train_feature_df)
    X_test = feature_pipeline.transform(test_feature_df)

    n_tfidf_features = get_n_tfidf_features(feature_pipeline)
    X_train_tfidf = X_train[:, :n_tfidf_features]
    X_test_tfidf = X_test[:, :n_tfidf_features]

    trained_models = train_all_models(X_train, X_train_tfidf, y_train)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name, model in trained_models.items():
        joblib.dump(model, config.MODELS_DIR / f"{name}.joblib")

    joblib.dump(feature_pipeline, config.MODELS_DIR / "feature_pipeline.joblib")
    joblib.dump(X_test, config.MODELS_DIR / "X_test.joblib")
    joblib.dump(y_test, config.MODELS_DIR / "y_test.joblib")
    joblib.dump(X_test_tfidf, config.MODELS_DIR / "X_test_tfidf.joblib")
    joblib.dump(n_tfidf_features, config.MODELS_DIR / "n_tfidf_features.joblib")

    return {
        "trained_models": trained_models,
        "X_train": X_train,
        "X_test": X_test,
        "X_test_tfidf": X_test_tfidf,
        "y_train": y_train,
        "y_test": y_test,
        "n_tfidf_features": n_tfidf_features,
        "feature_pipeline": feature_pipeline
    }


if __name__ == "__main__":
    print("Running models module...")
    if not config.RAW_CSV_PATH.exists():
        print(f"Info: Raw CSV file not found at '{config.RAW_CSV_PATH}'. Skipping full pipeline execution.", flush=True)
    else:
        try:
            results = run_full_pipeline()
            print("\nPipeline execution complete!")
            print(f"Number of training rows: {results['X_train'].shape[0]}")
            print(f"Number of testing rows:  {results['X_test'].shape[0]}")
            print(f"Artifacts saved in:      {config.MODELS_DIR}")
        except Exception as e:
            print(f"Error executing pipeline: {e}", file=sys.stderr)
            sys.exit(1)

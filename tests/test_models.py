import pytest
import numpy as np
import pandas as pd
import config
from src.features import build_feature_pipeline, prepare_feature_dataframe
from src.models import get_model_instance, train_all_models

def test_get_model_instance():
    for name in config.MODEL_NAMES:
        model = get_model_instance(name)
        assert model is not None
        # Verify it has fit and predict methods
        assert hasattr(model, "fit")
        assert hasattr(model, "predict")

def test_train_all_models():
    # Small synthetic input features and targets (simulates combined TF-IDF+metadata)
    X_train = np.array([
        [1.0, 0.5, 0.1, 0.2, 0.3, 0.4, 0.0, 1.0],
        [0.0, 0.1, 0.0, 0.0, 0.1, 0.0, 1.0, 0.0],
        [0.5, 0.2, 0.8, 0.9, 0.0, 1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
        [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 1.0]
    ])
    # Simulates TF-IDF-only slice (subset of columns, still non-negative) for naive_bayes
    X_train_tfidf = X_train[:, :5]
    y_train = np.array([0, 1, 0, 1, 0])
    fitted = train_all_models(X_train, X_train_tfidf, y_train)
    assert len(fitted) == 4
    for name in config.MODEL_NAMES:
        assert name in fitted
        # Verify prediction works using the correct feature set per model
        X_input = X_train_tfidf if name == "naive_bayes" else X_train
        preds = fitted[name].predict(X_input)
        assert len(preds) == 5

def test_no_data_leakage_vocabulary():
    # Training data with unique words
    df_train = pd.DataFrame({
        'text': [
            "cat dog mouse cat",
            "dog cat mouse"
        ]
    })
    # Test data with unique words that are different
    df_test = pd.DataFrame({
        'text': [
            "bird monkey giraffe",
            "giraffe monkey bird"
        ]
    })

    # Prepare feature DataFrames
    train_feat = prepare_feature_dataframe(df_train, text_col='text')
    test_feat = prepare_feature_dataframe(df_test, text_col='text')

    # Build pipeline
    pipeline = build_feature_pipeline()

    # Fit pipeline ONLY on training data
    pipeline.fit(train_feat)

    # Get vocabulary from TfidfVectorizer
    col_trans = pipeline.named_steps['features']
    tfidf_branch = col_trans.named_transformers_['tfidf_branch']
    vocabulary = tfidf_branch.vocabulary_

    # Assert vocabulary contains only training words
    assert "cat" in vocabulary or "dog" in vocabulary or "mouse" in vocabulary
    assert "bird" not in vocabulary
    assert "monkey" not in vocabulary
    assert "giraffe" not in vocabulary

    # Transform test data
    X_test = pipeline.transform(test_feat)

    # Verify that vocabulary has not changed and still only has train-only size
    assert len(tfidf_branch.vocabulary_) == len(vocabulary)

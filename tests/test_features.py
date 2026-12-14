import pytest
import pandas as pd
import numpy as np
import config
from src.features import compute_metadata_features, build_feature_pipeline, prepare_feature_dataframe

def test_compute_metadata_features_synthetic():
    text1 = "Hello, WORLD! Check http://example.com/ 123. <p>tag</p>"
    text2 = "Benign message."

    series = pd.Series([text1, text2], index=[10, 20])
    features_df = compute_metadata_features(series)

    assert list(features_df.columns) == config.METADATA_FEATURES
    assert list(features_df.index) == [10, 20]

    # Assert features for text1
    row1 = features_df.loc[10]
    assert row1['email_length'] == 55
    assert row1['word_count'] == 6
    assert row1['url_count'] == 1
    assert abs(row1['punctuation_ratio'] - (13 / 55)) < 1e-6
    assert abs(row1['uppercase_ratio'] - (7 / 34)) < 1e-6
    assert abs(row1['digit_ratio'] - (3 / 55)) < 1e-6
    assert row1['exclamation_count'] == 1
    assert row1['has_html'] == 1

    # Assert features for text2
    row2 = features_df.loc[20]
    assert row2['email_length'] == 15
    assert row2['word_count'] == 2
    assert row2['url_count'] == 0
    assert abs(row2['punctuation_ratio'] - (1 / 15)) < 1e-6
    assert abs(row2['uppercase_ratio'] - (1 / 13)) < 1e-6
    assert row2['digit_ratio'] == 0
    assert row2['exclamation_count'] == 0
    assert row2['has_html'] == 0

def test_build_feature_pipeline_fit_transform():
    # Build a small synthetic dataset
    data = pd.DataFrame({
        'text': [
            "Get your award today! Click http://win.com now!",
            "Normal email text with some words and normal sentences.",
            "Another standard benign text without any urls."
        ]
    })

    # Prepare feature DataFrame
    feature_df = prepare_feature_dataframe(data, text_col='text')
    assert list(feature_df.columns) == ['raw_text', 'cleaned_text']

    # Build pipeline
    pipeline = build_feature_pipeline()
    X = pipeline.fit_transform(feature_df)

    # Verify shape
    assert X.shape[0] == 3
    # Check that it produces some TF-IDF + 8 metadata features
    # Since min_df=2 or TFIDF properties are used, we expect a solid number of columns
    assert X.shape[1] > 8  # must be 8 metadata features + some tf-idf features

    # Verify we can also transform new data
    X_new = pipeline.transform(feature_df)
    assert X_new.shape == X.shape

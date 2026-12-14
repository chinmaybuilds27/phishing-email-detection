"""
Features Module for Phishing Email Detection.

This module is responsible for computing metadata features from raw text,
and combining them with a TF-IDF vectorization of preprocessed text into
a single sklearn-compatible feature pipeline.
"""

import sys
import string
import re
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

# Ensure project root is in path
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config
from src.preprocessing import extract_url_count, preprocess_series

def compute_metadata_features(raw_text_series: pd.Series) -> pd.DataFrame:
    """
    Computes exactly the 8 metadata features from raw text series,
    preserving the original index, and returning columns in config.METADATA_FEATURES order.
    """
    raw_text_series = raw_text_series.fillna("").astype(str)

    html_pattern = re.compile(r'<[a-zA-Z/][^>]*>')
    punctuation_set = set(string.punctuation)

    features_dict = {
        "email_length": [],
        "word_count": [],
        "url_count": [],
        "punctuation_ratio": [],
        "uppercase_ratio": [],
        "digit_ratio": [],
        "exclamation_count": [],
        "has_html": []
    }

    for text in raw_text_series:
        char_count = len(text)

        # word_count
        words = text.split()
        word_cnt = len(words)

        # url_count
        urls = extract_url_count(text)

        # punctuation_ratio
        punct_cnt = sum(1 for char in text if char in punctuation_set)
        punct_ratio = punct_cnt / char_count if char_count > 0 else 0.0

        # uppercase_ratio
        upper_cnt = sum(1 for char in text if char.isupper())
        alpha_cnt = sum(1 for char in text if char.isalpha())
        upper_ratio = upper_cnt / alpha_cnt if alpha_cnt > 0 else 0.0

        # digit_ratio
        digit_cnt = sum(1 for char in text if char.isdigit())
        dig_ratio = digit_cnt / char_count if char_count > 0 else 0.0

        # exclamation_count
        excl_cnt = text.count('!')

        # has_html
        has_html_flag = 1 if html_pattern.search(text) is not None else 0

        features_dict["email_length"].append(char_count)
        features_dict["word_count"].append(word_cnt)
        features_dict["url_count"].append(urls)
        features_dict["punctuation_ratio"].append(punct_ratio)
        features_dict["uppercase_ratio"].append(upper_ratio)
        features_dict["digit_ratio"].append(dig_ratio)
        features_dict["exclamation_count"].append(excl_cnt)
        features_dict["has_html"].append(has_html_flag)

    df = pd.DataFrame(features_dict, index=raw_text_series.index)
    return df[config.METADATA_FEATURES]

def build_feature_pipeline() -> Pipeline:
    """
    Builds a single sklearn Pipeline combining TF-IDF representation of 'cleaned_text'
    and scaled metadata features extracted from 'raw_text'.
    """
    metadata_pipeline = Pipeline([
        ('extractor', FunctionTransformer(compute_metadata_features)),
        ('scaler', StandardScaler())
    ])

    col_transformer = ColumnTransformer([
        ('tfidf_branch', TfidfVectorizer(
            max_features=config.TFIDF_MAX_FEATURES,
            min_df=config.TFIDF_MIN_DF,
            ngram_range=config.TFIDF_NGRAM_RANGE
        ), 'cleaned_text'),
        ('metadata_branch', metadata_pipeline, 'raw_text')
    ])

    return Pipeline([
        ('features', col_transformer)
    ])

def prepare_feature_dataframe(df: pd.DataFrame, text_col='text') -> pd.DataFrame:
    """
    Extracts raw text and runs preprocessing to construct the two-column
    DataFrame required by build_feature_pipeline.
    """
    res_df = pd.DataFrame(index=df.index)
    res_df['raw_text'] = df[text_col].astype(str)
    res_df['cleaned_text'] = preprocess_series(df[text_col])
    return res_df

if __name__ == "__main__":
    print("Running features module...")
    loaded_csv_path = config.PROCESSED_DATA_DIR / "phishing_email_loaded.csv"
    if loaded_csv_path.exists():
        print(f"Loading data from {loaded_csv_path}...")
        df = pd.read_csv(loaded_csv_path)

        print("Preparing feature DataFrame...")
        feature_df = prepare_feature_dataframe(df)

        print("Building feature pipeline and fit-transforming...")
        pipeline = build_feature_pipeline()
        X = pipeline.fit_transform(feature_df)

        print(f"Feature matrix shape: {X.shape}")

        col_trans = pipeline.named_steps['features']
        tfidf_vec = col_trans.named_transformers_['tfidf_branch']
        n_tfidf_features = len(tfidf_vec.get_feature_names_out())
        print(f"Number of TF-IDF features: {n_tfidf_features}")
        print(f"Number of Metadata features: {len(config.METADATA_FEATURES)}")
    else:
        print(f"Info: Loaded CSV not found at {loaded_csv_path}. Skipping smoke test.")

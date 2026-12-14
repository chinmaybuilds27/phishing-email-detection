import pytest
import pandas as pd
from pathlib import Path
import config
from src.data_loader import load_raw_data, DataLoadError, LoadReport
def test_missing_file_error(tmp_path):
    non_existent = tmp_path / "non_existent.csv"
    with pytest.raises(DataLoadError) as excinfo:
        load_raw_data(non_existent)
    assert "Raw CSV file not found at" in str(excinfo.value)
def test_missing_column_error(tmp_path):
    csv_content = "wrong_text,label\nhello,0\n"
    csv_file = tmp_path / "invalid_cols.csv"
    csv_file.write_text(csv_content)
    with pytest.raises(DataLoadError) as excinfo:
        load_raw_data(csv_file)
    assert "Required columns" in str(excinfo.value)
    assert "Actual columns found" in str(excinfo.value)
def test_missing_text_and_label_handling(tmp_path):
    csv_content = (
        "body,label\n"
        "Valid text here,ham\n"
        ",ham\n"
        "   ,spam\n"
        "Another valid text,invalid_label\n"
        "Valid text 2,1\n"
    )
    csv_file = tmp_path / "missing_data.csv"
    csv_file.write_text(csv_content)
    df, report = load_raw_data(csv_file)
    assert report.n_rows_raw == 5
    assert report.n_missing_text == 2
    assert report.n_missing_label == 1
    assert report.n_rows_final == 2
    assert len(df) == 2
    assert df.iloc[0]['text'] == "Valid text here"
    assert df.iloc[0]['label'] == 0
    assert df.iloc[1]['text'] == "Valid text 2"
    assert df.iloc[1]['label'] == 1
def test_exact_and_conflicting_duplicates(tmp_path):
    csv_content = (
        "body,label\n"
        "Unique text,ham\n"
        "Exact duplicate,spam\n"
        "Exact duplicate,spam\n"
        "Conflicting text,ham\n"
        "Conflicting text,spam\n"
    )
    csv_file = tmp_path / "duplicates.csv"
    csv_file.write_text(csv_content)
    df, report = load_raw_data(csv_file)
    assert report.n_rows_raw == 5
    assert report.n_conflicting_label_duplicates == 2
    assert report.n_exact_duplicates == 1
    assert report.n_rows_final == 2
    assert "Unique text" in df['text'].values
    assert "Exact duplicate" in df['text'].values
    assert "Conflicting text" not in df['text'].values
def test_near_duplicate_flagging(tmp_path):
    csv_content = (
        "body,label\n"
        "this is a long test email that consists of about thirty words designed to test near duplicate detection using character five shingles with threshold eighty-eight percent today,spam\n"
        "this is a long test email that consists of about thirty words designed to test near duplicate detection using character five shingles with threshold eighty-eight percent tomorrow,spam\n"
        "completely different email with different words and contents,ham\n"
    )
    csv_file = tmp_path / "near_duplicates.csv"
    csv_file.write_text(csv_content)
    # Run with default config.NEAR_DUPLICATE_THRESHOLD (which is 0.88)
    df, report = load_raw_data(csv_file)
    assert report.n_near_duplicates == 2
    assert df.iloc[0]['is_near_duplicate'] == True
    assert df.iloc[1]['is_near_duplicate'] == True
    assert df.iloc[2]['is_near_duplicate'] == False
def test_short_email_flagging(tmp_path):
    csv_content = (
        "body,label\n"
        "Short,ham\n"
        "This is a long enough email text.,ham\n"
    )
    csv_file = tmp_path / "short.csv"
    csv_file.write_text(csv_content)
    original_min_len = config.MIN_TEXT_LENGTH_CHARS
    config.MIN_TEXT_LENGTH_CHARS = 10
    try:
        df, report = load_raw_data(csv_file)
        assert report.n_too_short == 1
        assert df.iloc[0]['is_too_short'] == True
        assert df.iloc[1]['is_too_short'] == False
    finally:
        config.MIN_TEXT_LENGTH_CHARS = original_min_len

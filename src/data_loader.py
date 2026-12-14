"""
Data Loader Module for Phishing Email Detection.

This module implements the raw data loading, validation, and cleaning pipeline.
It handles missing values, label normalization, duplicate detection, conflicting label
resolution, near-duplicate flagging (via shingled Jaccard similarity with length bucketing),
and short-email flagging.
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field

# Ensure project root is in path
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

class DataLoadError(Exception):
    """Exception raised for errors during raw data loading and validation."""
    pass

@dataclass
class LoadReport:
    """Tracks metrics and statistics of the loaded and cleaned dataset."""
    n_rows_raw: int = 0
    n_missing_text: int = 0
    n_missing_label: int = 0
    n_exact_duplicates: int = 0
    n_conflicting_label_duplicates: int = 0
    n_near_duplicates: int = 0
    n_too_short: int = 0
    n_rows_final: int = 0
    notes: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        lines = [
            "=== DATA LOAD REPORT ===",
            f"Raw Rows Loaded:                 {self.n_rows_raw}",
            f"Missing Text Rows Dropped:       {self.n_missing_text}",
            f"Missing/Invalid Label Dropped:   {self.n_missing_label}",
            f"Conflicting Label Rows Dropped:  {self.n_conflicting_label_duplicates}",
            f"Exact Duplicate Rows Dropped:    {self.n_exact_duplicates}",
            f"Near-Duplicate Rows Flagged:     {self.n_near_duplicates}",
            f"Too Short Rows Flagged:          {self.n_too_short}",
            f"Final Rows Retained:             {self.n_rows_final}",
            "Notes:"
        ]
        for note in self.notes:
            lines.append(f" - {note}")
        return "\n".join(lines)

def _get_shingles(text: str, k: int = 5) -> set[str]:
    """Generates character k-shingles from the text."""
    if not isinstance(text, str):
        return set()
    text = text.lower().strip()
    if len(text) < k:
        return {text}
    shingles = set()
    for i in range(len(text) - k + 1):
        shingles.add(text[i:i+k])
    return shingles

def load_raw_data(csv_path: Path = config.RAW_CSV_PATH) -> tuple[pd.DataFrame, LoadReport]:
    """
    Loads, validates, cleans, and flags the raw email dataset.

    Args:
        csv_path: Path to the raw CSV file.

    Returns:
        tuple of (cleaned_dataframe, LoadReport)
    """
    report = LoadReport()

    # a. Check if file exists
    if not csv_path.exists():
        raise DataLoadError(
            f"Raw CSV file not found at: '{csv_path}'.\n"
            f"Please ensure the file exists at this path or configure RAW_CSV_PATH in config.py."
        )

    # Load file
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        raise DataLoadError(f"Failed to read CSV file at '{csv_path}': {e}")

    report.n_rows_raw = len(df)

    # b. Validate config.TEXT_COLUMN and config.LABEL_COLUMN exist
    if config.TEXT_COLUMN not in df.columns or config.LABEL_COLUMN not in df.columns:
        raise DataLoadError(
            f"Required columns '{config.TEXT_COLUMN}' and/or '{config.LABEL_COLUMN}' "
            f"not found in CSV. Actual columns found: {list(df.columns)}"
        )

    # Rename columns to standard 'text' / 'label' for standard processing
    df = df.rename(columns={config.TEXT_COLUMN: 'text', config.LABEL_COLUMN: 'label'})

    # c. Drops rows with missing/empty text
    missing_text_mask = df['text'].isna() | (df['text'].astype(str).str.strip() == "")
    report.n_missing_text = int(missing_text_mask.sum())
    df = df[~missing_text_mask].copy()
    df['text'] = df['text'].astype(str)

    # d. Normalizes labels to {0,1}, drops unrecognized/missing labels
    def normalize_label(val):
        if pd.isna(val):
            return None
        val_str = str(val).strip().lower()
        if val_str in ('0', '0.0', 'ham', 'benign'):
            return 0
        elif val_str in ('1', '1.0', 'spam', 'phish', 'phishing'):
            return 1
        else:
            return None

    normalized_labels = df['label'].apply(normalize_label)
    missing_label_mask = normalized_labels.isna()
    report.n_missing_label = int(missing_label_mask.sum())
    df = df[~missing_label_mask].copy()
    df['label'] = normalized_labels[~missing_label_mask].astype(int)

    # f. Detects duplicate text with CONFLICTING labels, drops all such rows
    label_counts = df.groupby('text')['label'].nunique()
    conflicting_texts = label_counts[label_counts > 1].index
    conflicting_mask = df['text'].isin(conflicting_texts)
    report.n_conflicting_label_duplicates = int(conflicting_mask.sum())
    df = df[~conflicting_mask].copy()

    # e. Detects exact duplicate text, keeps first occurrence
    duplicate_mask = df.duplicated(subset=['text'], keep='first')
    report.n_exact_duplicates = int(duplicate_mask.sum())
    df = df[~duplicate_mask].copy()

    # Reset index before flagging
    df = df.reset_index(drop=True)

    # g. Flags near-duplicates via shingled Jaccard similarity (length-bucketed / sorted)
    texts = df['text'].tolist()
    shingles_list = [_get_shingles(t) for t in texts]
    shingle_counts = [len(s) for s in shingles_list]
    sorted_indices = sorted(range(len(texts)), key=lambda idx: shingle_counts[idx])

    is_near_duplicate = [False] * len(texts)
    threshold = config.NEAR_DUPLICATE_THRESHOLD

    for i_idx in range(len(texts)):
        idx_i = sorted_indices[i_idx]
        s_i = shingle_counts[idx_i]
        shingles_i = shingles_list[idx_i]
        if s_i == 0:
            continue

        for j_idx in range(i_idx + 1, len(texts)):
            idx_j = sorted_indices[j_idx]
            s_j = shingle_counts[idx_j]

            # If the ratio of shingle counts is less than the threshold, Jaccard similarity
            # cannot be >= threshold, so we can stop searching.
            if s_j > 0 and (s_i / s_j) < threshold:
                break

            shingles_j = shingles_list[idx_j]
            if not shingles_j:
                continue

            intersection = len(shingles_i.intersection(shingles_j))
            union = len(shingles_i.union(shingles_j))
            if union > 0:
                sim = intersection / union
                if sim >= threshold:
                    is_near_duplicate[idx_i] = True
                    is_near_duplicate[idx_j] = True

    df['is_near_duplicate'] = is_near_duplicate
    report.n_near_duplicates = int(sum(is_near_duplicate))

    # h. Flags emails shorter than config.MIN_TEXT_LENGTH_CHARS
    is_too_short = df['text'].apply(lambda x: len(x) < config.MIN_TEXT_LENGTH_CHARS)
    df['is_too_short'] = is_too_short
    report.n_too_short = int(is_too_short.sum())

    # Final stats
    report.n_rows_final = len(df)
    report.notes.append(f"Successfully processed raw data. Retained {report.n_rows_final} of {report.n_rows_raw} original rows.")

    return df, report

if __name__ == "__main__":
    print("Running Data Loader...")
    try:
        cleaned_df, report = load_raw_data()
        print("\n" + str(report) + "\n")

        # Ensure output directory exists
        config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        out_path = config.PROCESSED_DATA_DIR / "phishing_email_loaded.csv"
        print(f"Saving cleaned and flagged data to: {out_path}")
        cleaned_df.to_csv(out_path, index=False)
        print("Data saved successfully.")
    except DataLoadError as e:
        print(f"\nERROR: Data loading failed!\n{e}\n", file=sys.stderr)
        sys.exit(1)

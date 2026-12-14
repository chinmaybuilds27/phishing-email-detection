"""
Preprocessing Module for Phishing Email Detection.

This module implements a comprehensive text cleaning and preprocessing pipeline
specifically designed to prepare raw email texts for phishing detection classifiers.

Key Functions:
- strip_html: Removes HTML markup from email content.
- extract_url_count: Counts the occurrence of URLs in raw email text.
- normalize_text: Handles case normalization, whitespace normalization, and unicode artifacts.
- remove_urls: Replaces or strips URLs with a special token or empty string.
- tokenize: Tokenizes text into words.
- handle_punctuation: Strips general punctuation but preserves '!' and '?' as distinct tokens.
- lemmatize_pos_aware: Lemmatizes tokens using POS-aware spaCy or WordNet fallback.
- preprocess_email: Chained pipeline for a single email body.
- preprocess_series: Row-wise application of preprocess_email on pandas Series.
"""

import os
import re
import sys
import string
import unicodedata
from pathlib import Path
from bs4 import BeautifulSoup
import pandas as pd
import numpy as np
import nltk

# Ensure project root is in path to import config cleanly
sys.path.append(str(Path(__file__).resolve().parents[1]))
import config

# Compile URL regex once for efficiency
URL_REGEX = re.compile(r'https?://[^\s<>"]+|www\.[^\s<>"]+', re.IGNORECASE)

_spacy_nlp = None
_nltk_downloaded = False

def _download_nltk_resources():
    """
    Downloads NLTK resources in a guarded fashion to avoid unnecessary network calls
    and handle errors gracefully. Guarded by a module-level download flag.
    """
    global _nltk_downloaded
    if _nltk_downloaded:
        return
    for res in ['punkt', 'punkt_tab', 'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng', 'wordnet', 'omw-1.4']:
        try:
            nltk.download(res, quiet=True)
        except Exception as e:
            # Silently pass or warn
            pass
    _nltk_downloaded = True

def _get_spacy_nlp():
    """
    Retrieves the configured spaCy NLP object. If it is not already loaded,
    attempts to load it. If it fails to load, attempts to download it.
    """
    global _spacy_nlp
    if _spacy_nlp is None:
        try:
            import spacy
            try:
                _spacy_nlp = spacy.load(config.SPACY_MODEL)
            except (OSError, SystemExit):
                try:
                    import spacy.cli
                    spacy.cli.download(config.SPACY_MODEL)
                    _spacy_nlp = spacy.load(config.SPACY_MODEL)
                except (Exception, SystemExit) as e:
                    print(f"Warning: Failed to load/download spaCy model '{config.SPACY_MODEL}': {e}. Falling back to NLTK.", flush=True)
                    _spacy_nlp = None
        except ImportError:
            _spacy_nlp = None
    return _spacy_nlp

def strip_html(text: str) -> str:
    """
    Strips HTML tags from the input text using BeautifulSoup.
    If the text is not a string or is empty, returns an empty string.
    Uses 'html.parser' for parsing and normalizes extra spaces.
    """
    if not isinstance(text, str):
        return ""
    if not text:
        return ""
    soup = BeautifulSoup(text, "html.parser")
    cleaned = soup.get_text(separator=" ")
    return re.sub(r'\s+', ' ', cleaned).strip()

def extract_url_count(text: str) -> int:
    """
    Extracts and returns the count of URLs found in the text.
    Uses URL_REGEX to identify URLs.
    """
    if not isinstance(text, str):
        return 0
    if not text:
        return 0
    return len(URL_REGEX.findall(text))

def normalize_text(text: str) -> str:
    """
    Normalizes the input text:
    - Lowercases the text
    - Strips/replaces extra whitespace (including tabs, newlines, non-breaking spaces)
    - Decomposes and normalizes unicode character encodings using NFKD normalization
    """
    if not isinstance(text, str):
        return ""
    if not text:
        return ""

    # Lowercase
    text = text.lower()

    # Unicode decomposition
    text = unicodedata.normalize('NFKD', text)

    # Replace whitespace artifacts
    text = re.sub(r'[\r\n\t\xa0\u200b]+', ' ', text)

    # Normalize multiple spaces to single space and strip
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def remove_urls(text: str, replacement: str = "<URL>") -> str:
    """
    Replaces all URLs matching URL_REGEX with the specified replacement token.
    Defaults to replacing with "<URL>".
    Passes an empty string to fully strip URLs.
    """
    if not isinstance(text, str):
        return ""
    if not text:
        return ""
    return URL_REGEX.sub(replacement, text)

def handle_punctuation(text: str) -> str:
    """
    Strips general punctuation from the text except preserves '!' and '?'
    as separate tokens. Handles the preservation of special placeholders
    like "<URL>" during the punctuation cleaning process.
    """
    if not isinstance(text, str):
        return ""
    if not text:
        return ""

    # Replace "<URL>" with a unique, alphanumeric placeholder that contains no punctuation
    text = re.sub(r'<url>', 'URLPLACEHOLDER', text, flags=re.IGNORECASE)

    # Python's default punctuation: !"#$%&'()*+,-./:;<=>?@[\]^_`{|}~
    keep = {'!', '?'}
    out = []
    for char in text:
        if char in keep:
            out.append(f" {char} ")
        elif char in string.punctuation:
            out.append(" ")
        else:
            out.append(char)

    processed_text = "".join(out)

    # Restore "<URL>" placeholder
    processed_text = re.sub(r'URLPLACEHOLDER', '<URL>', processed_text, flags=re.IGNORECASE)

    # Normalize spaces
    return re.sub(r'\s+', ' ', processed_text).strip()

def tokenize(text: str) -> list[str]:
    """
    Tokenizes the input text using nltk.word_tokenize.
    Ensures that the punctuation has been processed beforehand.
    Guards NLTK resource downloading inside a try-except block.
    Protects the '<URL>' placeholder from being split into '<', 'URL', and '>'.
    """
    if not isinstance(text, str):
        return []
    if not text:
        return []

    _download_nltk_resources()

    # Apply punctuation handling
    cleaned_text = handle_punctuation(text)

    # Replace "<URL>" with alphanumeric token to protect from NLTK tokenization split
    protected_text = re.sub(r'<url>', 'URLPLACEHOLDER', cleaned_text, flags=re.IGNORECASE)

    try:
        raw_tokens = nltk.word_tokenize(protected_text)
    except Exception as e:
        print(f"NLTK tokenization failed, falling back to split(): {e}", flush=True)
        raw_tokens = protected_text.split()

    # Restore "<URL>" in the token list
    tokens = []
    for tok in raw_tokens:
        if tok.upper() == 'URLPLACEHOLDER':
            tokens.append('<URL>')
        else:
            tokens.append(tok)

    return tokens

def lemmatize_pos_aware(tokens: list[str]) -> list[str]:
    """
    Lemmatizes a list of tokens in a POS-aware manner.
    - If config.USE_SPACY is True and the configured spaCy model is loadable,
      utilizes spaCy's lemmatizer with its automatically inferred POS tags.
    - Otherwise, falls back to NLTK WordNetLemmatizer with part-of-speech mapping
      via NLTK's averaged_perceptron_tagger.
    """
    if not tokens:
        return []

    if config.USE_SPACY:
        nlp = _get_spacy_nlp()
        if nlp is not None:
            try:
                from spacy.tokens import Doc
                # Create doc directly from words to preserve the exact same tokens
                doc = Doc(nlp.vocab, words=tokens)
                # Run NLP pipeline to compute tagger and lemmatizer on the tokens
                for name, proc in nlp.pipeline:
                    doc = proc(doc)
                return [token.lemma_ for token in doc]
            except Exception as e:
                print(f"spaCy POS-aware lemmatization failed: {e}. Falling back to NLTK.", flush=True)

    # Fallback to NLTK
    _download_nltk_resources()
    from nltk.stem import WordNetLemmatizer
    from nltk.corpus import wordnet

    def _get_wordnet_pos(tag):
        if tag.startswith('J'):
            return wordnet.ADJ
        elif tag.startswith('V'):
            return wordnet.VERB
        elif tag.startswith('N'):
            return wordnet.NOUN
        elif tag.startswith('R'):
            return wordnet.ADV
        else:
            return wordnet.NOUN

    try:
        lemmatizer = WordNetLemmatizer()
        tagged = nltk.pos_tag(tokens)
        return [lemmatizer.lemmatize(word, pos=_get_wordnet_pos(tag)) for word, tag in tagged]
    except Exception as e:
        print(f"NLTK POS-aware lemmatization failed: {e}. Returning tokens unmodified.", flush=True)
        return tokens

def preprocess_email(text: str) -> str:
    """
    Full pipeline function that chains:
    strip_html -> normalize_text -> remove_urls -> tokenize -> lemmatize_pos_aware -> rejoin to string.
    If the text is not a string, returns an empty string.
    """
    if not isinstance(text, str):
        return ""
    if not text:
        return ""

    text_stripped = strip_html(text)
    text_normalized = normalize_text(text_stripped)
    text_no_urls = remove_urls(text_normalized)
    tokens = tokenize(text_no_urls)
    lemmatized = lemmatize_pos_aware(tokens)

    return " ".join(lemmatized)

def preprocess_series(series: pd.Series, show_progress: bool = True) -> pd.Series:
    """
    Applies preprocess_email row-wise to a pandas Series of raw email texts.
    Maintains the same index.
    Uses tqdm for a progress bar if show_progress is True and tqdm is installed,
    otherwise falls back to plain apply.
    """
    if not isinstance(series, pd.Series):
        raise TypeError("Input must be a pandas Series.")

    has_tqdm = False
    if show_progress:
        try:
            from tqdm import tqdm
            tqdm.pandas(desc="Preprocessing emails")
            has_tqdm = True
        except ImportError:
            has_tqdm = False

    if has_tqdm:
        return series.progress_apply(preprocess_email)
    else:
        return series.apply(preprocess_email)

if __name__ == "__main__":
    print("Running preprocessing pipeline...")
    # Load input file
    input_path = config.PROCESSED_DATA_DIR / "phishing_email_loaded.csv"
    output_path = config.PROCESSED_DATA_DIR / "phishing_email_preprocessed.csv"

    if input_path.exists():
        print(f"Loading loaded data from {input_path}...")
        df = pd.read_csv(input_path)
        if 'text' not in df.columns:
            print("Error: 'text' column not found in input data.", file=sys.stderr)
            sys.exit(1)

        print("Preprocessing 'text' column...")
        # Run preprocessing
        df['cleaned_text'] = preprocess_series(df['text'], show_progress=True)

        # Ensure output directory exists
        config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

        print(f"Saving preprocessed data to {output_path}...")
        df.to_csv(output_path, index=False)

        print("\nBefore and After Examples for 3 rows:")
        examples = df[['text', 'cleaned_text']].head(3)
        for idx, row in examples.iterrows():
            print(f"\n--- Row {idx} ---")
            print(f"Original: {row['text']}")
            print(f"Cleaned : {row['cleaned_text']}")
    else:
        print(f"Info: Input file {input_path} does not exist yet. Skipping CSV preprocessing.", flush=True)

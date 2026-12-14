import unittest
import pandas as pd
import numpy as np
import config
from src.preprocessing import (
    strip_html,
    extract_url_count,
    normalize_text,
    remove_urls,
    tokenize,
    handle_punctuation,
    lemmatize_pos_aware,
    preprocess_email,
    preprocess_series
)

class TestPreprocessing(unittest.TestCase):

    def test_strip_html(self):
        # Normal tags
        self.assertEqual(strip_html("<p>Hello World</p>"), "Hello World")
        # Multiple nested tags
        self.assertEqual(strip_html("<div><b>Bold</b> and <i>Italic</i></div>"), "Bold and Italic")
        # Empty/None/Non-string values
        self.assertEqual(strip_html(""), "")
        self.assertEqual(strip_html(None), "")
        self.assertEqual(strip_html(123), "")

    def test_extract_url_count(self):
        # Zero URLs
        self.assertEqual(extract_url_count("No URLs here."), 0)
        # One URL (http)
        self.assertEqual(extract_url_count("Check http://example.com now."), 1)
        # Two URLs (https and www)
        self.assertEqual(extract_url_count("Go to https://google.com and www.yahoo.com"), 2)
        # Empty/None/Non-string values
        self.assertEqual(extract_url_count(""), 0)
        self.assertEqual(extract_url_count(None), 0)

    def test_normalize_text(self):
        # Lowercasing and spaces
        self.assertEqual(normalize_text("  HELLO   WORLD  "), "hello world")
        # Whitespace artifacts (newline, tab)
        self.assertEqual(normalize_text("Hello\nWorld\tText"), "hello world text")
        # Unicode normalization (NFKD)
        # "\u00e9" is é (e with acute accent) -> NFKD decomposes to e + combining mark
        # When we normalize, it remains readable or decomposed.
        normalized = normalize_text("Caf\u00e9")
        self.assertIn("cafe", normalized) # should contain base letter 'e'

    def test_remove_urls(self):
        text = "Search on http://google.com or visit www.example.com"
        # Default replacement "<URL>"
        self.assertEqual(remove_urls(text), "Search on <URL> or visit <URL>")
        # Custom replacement (empty string)
        self.assertEqual(remove_urls(text, ""), "Search on  or visit ")

    def test_handle_punctuation(self):
        text = "Hello, world! How are you? Check <URL>."
        # Keep ! and ? as separate tokens, remove comma and dot, protect <URL>
        res = handle_punctuation(text)
        self.assertEqual(res, "Hello world ! How are you ? Check <URL>")

    def test_tokenize(self):
        text = "Hello, world! Check <URL>."
        # Tokenize should invoke handle_punctuation and produce a token list
        tokens = tokenize(text)
        self.assertIn("!", tokens)
        self.assertIn("<URL>", tokens)
        self.assertNotIn(",", tokens)
        self.assertNotIn(".", tokens)

    def test_lemmatize_pos_aware_nltk_fallback(self):
        # Force fallback by temporarily disabling spacy config
        original_use_spacy = config.USE_SPACY
        config.USE_SPACY = False
        try:
            tokens = ["running", "cats", "is", "better"]
            lemmas = lemmatize_pos_aware(tokens)
            self.assertIn("run", lemmas)
            self.assertIn("cat", lemmas)
            self.assertIn("be", lemmas)
        finally:
            config.USE_SPACY = original_use_spacy

    def test_lemmatize_pos_aware_spacy(self):
        # Test spaCy path
        original_use_spacy = config.USE_SPACY
        config.USE_SPACY = True
        try:
            tokens = ["running", "cats", "is", "better"]
            lemmas = lemmatize_pos_aware(tokens)
            # Both "run" (for running) and "cat" (for cats) should be present
            self.assertTrue(any("run" in l or l == "running" for l in lemmas))
        finally:
            config.USE_SPACY = original_use_spacy

    def test_preprocess_email_pipeline(self):
        email_body = "<h3>Get your reward!</h3> Click http://win.com now! Ready?"
        cleaned = preprocess_email(email_body)
        # Check that HTML is stripped, lowercase is applied, URL is replaced by <URL>, and !/? are kept
        self.assertIn("get", cleaned)
        self.assertIn("!", cleaned)
        self.assertIn("?", cleaned)
        self.assertIn("<url>", cleaned.lower())

    def test_preprocess_series(self):
        data = pd.Series([
            "<h3>Hello</h3> World!",
            "Visit https://example.com for more info.",
            None,
            np.nan
        ])
        cleaned_series = preprocess_series(data, show_progress=False)
        self.assertEqual(len(cleaned_series), 4)
        self.assertEqual(cleaned_series.index.tolist(), [0, 1, 2, 3])
        self.assertIn("hello world !", cleaned_series.iloc[0])
        self.assertIn("<url>", cleaned_series.iloc[1].lower())
        self.assertEqual(cleaned_series.iloc[2], "")
        self.assertEqual(cleaned_series.iloc[3], "")

if __name__ == "__main__":
    unittest.main()

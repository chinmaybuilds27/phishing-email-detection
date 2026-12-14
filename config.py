import os
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"
PLOTS_DIR = OUTPUTS_DIR / "plots"
REPORTS_DIR = OUTPUTS_DIR / "reports"

# Canonical raw data file name choice: "phishing_email.csv"
RAW_CSV_PATH = RAW_DATA_DIR / "phishing_email.csv"
PROCESSED_CSV_PATH = PROCESSED_DATA_DIR / "phishing_emails_preprocessed.csv"

TEXT_COLUMN = "body"
LABEL_COLUMN = "label"

# Preprocessing configs
RANDOM_SEED = 42
MIN_TEXT_LENGTH_CHARS = 10
NEAR_DUPLICATE_THRESHOLD = 0.88
USE_SPACY = False
SPACY_MODEL = "en_core_web_sm"

# TFIDF configs
TFIDF_MAX_FEATURES = 5000
TFIDF_MIN_DF = 2
TFIDF_NGRAM_RANGE = (1, 2)

# Features (8 metadata features reconciled)
METADATA_FEATURES = [
    "email_length",
    "word_count",
    "url_count",
    "punctuation_ratio",
    "uppercase_ratio",
    "digit_ratio",
    "exclamation_count",
    "has_html"
]

# Splitting and CV
TEST_SIZE = 0.2
STRATIFY = True
CV_FOLDS = 5

# Models and params (reconciled "neural_network" instead of "mlp")
MODEL_NAMES = ["logistic_regression", "random_forest", "naive_bayes", "neural_network"]
MODEL_PARAMS = {
    "logistic_regression": {"C": 1.0, "max_iter": 1000, "random_state": RANDOM_SEED},
    "random_forest": {"n_estimators": 100, "max_depth": None, "random_state": RANDOM_SEED},
    "naive_bayes": {},
    "neural_network": {"hidden_layer_sizes": (100,), "max_iter": 500, "random_state": RANDOM_SEED}
}

def ensure_directories():
    """Ensures all required project directories exist."""
    directories = [
        DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        OUTPUTS_DIR,
        MODELS_DIR,
        PLOTS_DIR,
        REPORTS_DIR
    ]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    ensure_directories()

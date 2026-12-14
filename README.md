# Phishing Email Detection

An academic defensive machine-learning project for classifying emails as phishing or legitimate. The code preprocesses text, combines TF-IDF with email metadata features, compares scikit-learn classifiers, and evaluates performance. It does not generate or send emails.

## Contents

- config.py: project configuration.
- src/: data loading, preprocessing, feature preparation, model training, and evaluation.
- tests/: unit test source.

## Data and evaluation

This source-only release does not include the real email dataset, notebook, submitted report, slides, or trained models. Use only data you have permission to process. The original experiment is not reproduced by this upload. The Python files passed a syntax check; the full test suite was not run in the publishing environment.

## Local setup

Use a Python virtual environment and install the dependencies in requirements.txt. Run python -m pytest from the repository root to try the included tests. Training requires a separately obtained, authorized dataset in the format expected by the data loader.

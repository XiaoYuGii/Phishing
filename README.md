# Phishing Email Detection Model

A scikit-learn pipeline that classifies emails as **Phishing** or **Safe** using
a combination of TF-IDF text features and hand-crafted URL/keyword heuristics.

## Files

| File | Purpose |
|---|---|
| `dataset_generator.py` | Generates a labeled synthetic dataset of phishing/legitimate emails (`emails_dataset.csv`). Swap this out for a real dataset (see below). |
| `feature_extraction.py` | Extracts features: TF-IDF text vectors + hand-crafted signals (URL count, IP-based URLs, shortened links, suspicious TLDs, keyword/urgency counts, HTML tags, etc.) |
| `train_model.py` | Trains & compares 3 classifiers (Naive Bayes, Logistic Regression, Random Forest), evaluates accuracy/precision/recall/F1/ROC-AUC, saves confusion matrices, and persists the best model. |
| `outputs/` | Generated after running — trained model (`.joblib`), confusion matrix images, feature importance chart, model comparison chart. |

## How to run

```bash
pip install scikit-learn pandas numpy matplotlib seaborn joblib

python dataset_generator.py   # creates emails_dataset.csv
python train_model.py         # trains, evaluates, saves outputs/
```

## What it does

1. **Dataset**: 800 emails (400 phishing / 400 legitimate), including some
   deliberately ambiguous "hard" examples (e.g. legitimate IT/HR emails that
   use urgent language, and low-key phishing that mimics routine business email)
   so the classifier isn't just matching an obvious template.

2. **Feature extraction** (`feature_extraction.py`):
   - **TF-IDF** (unigrams + bigrams, top 500 terms) over subject + body text.
   - **Hand-crafted heuristics**:
     - Number of URLs, IP-address-based URLs, shortened links (bit.ly, etc.)
     - Suspicious top-level domains (.tk, .xyz, .top, .buzz, ...)
     - Counts of suspicious keywords ("verify", "suspended", "click here", "password", ...)
     - Urgency-language counts ("urgent", "immediately", "act now", ...)
     - Exclamation mark count, keyword density, HTML tag presence, `@` in URL, uppercase ratio

3. **Models compared**: Multinomial Naive Bayes, Logistic Regression, Random
   Forest (300 trees). The best model (by F1-score) is saved to
   `outputs/best_model.joblib` along with the fitted TF-IDF vectorizer and
   hand-crafted feature extractor, so it can be reloaded and reused without
   retraining.

4. **Evaluation**: accuracy, precision, recall, F1, ROC-AUC, and a confusion
   matrix (saved as a PNG heatmap) for each model, plus a bar-chart model
   comparison and (for Random Forest) a feature-importance chart.

5. **Demo**: the script classifies 4 brand-new example emails not in the
   training set and prints the predicted label with phishing probability.

## Loading the saved model later

```python
import joblib
from feature_extraction import build_feature_matrix
import pandas as pd

model = joblib.load("outputs/best_model.joblib")
tfidf = joblib.load("outputs/tfidf_vectorizer.joblib")
hand_crafted = joblib.load("outputs/hand_crafted_extractor.joblib")

new_emails = pd.Series(["Verify your account now at http://fake-bank-alert.xyz/login"])
X = build_feature_matrix(new_emails, tfidf, hand_crafted, fit=False)
pred = model.predict(X)          # 1 = Phishing, 0 = Safe
proba = model.predict_proba(X)   # confidence
```

## Important notes / limitations

- **This dataset is synthetic**, built from a limited set of email templates. Accuracy
  on it (near 100%) reflects how separable those templates are — it is a
  **demonstration of the pipeline**, not a benchmark of real-world performance.
- For production use, replace `dataset_generator.py`'s output with a real,
  larger, more diverse labeled dataset, e.g.:
  - [Nazario Phishing Corpus](https://monkey.org/~jose/phishing/)
  - Enron Email Dataset (as a source of legitimate email)
  - Public Kaggle phishing-email datasets
  The rest of the pipeline (feature extraction, training, evaluation) works
  unchanged on any (text, label) email dataset.
- Real-world phishing detection in production also typically incorporates:
  sender reputation/SPF-DKIM-DMARC checks, attachment scanning, and
  organization-specific allow/deny lists — this project focuses on the
  content/URL classification component only.

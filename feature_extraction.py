"""
Feature engineering for phishing email detection.

Two families of features are combined:
1. Hand-crafted structural/heuristic features (URL count, IP-based URLs,
   shortened URLs, suspicious keyword counts, urgency language, HTML/exclamation
   density, etc.) - these are the signals security analysts typically look for.
2. TF-IDF features over the raw email text - captures broader vocabulary
   patterns that hand-crafted rules might miss.

`build_feature_matrix` combines both into a single sparse feature matrix
that can be fed directly into a scikit-learn classifier.
"""

import re
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.base import BaseEstimator, TransformerMixin

URL_REGEX = re.compile(r"https?://[^\s]+")
IP_URL_REGEX = re.compile(r"https?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}")
SHORTENER_DOMAINS = ["bit.ly", "tinyurl", "goo.gl", "t.co", "ow.ly"]

SUSPICIOUS_KEYWORDS = [
    "verify", "urgent", "suspend", "suspended", "confirm", "click here",
    "update your", "account", "password", "login", "limited", "restricted",
    "act now", "immediately", "security alert", "unauthorized", "claim",
    "winner", "prize", "free", "congratulations", "expire", "expires",
    "bank", "credit card", "ssn", "social security", "refund",
]

URGENCY_WORDS = [
    "urgent", "immediately", "now", "asap", "warning", "alert", "action required",
    "final notice", "deadline", "expire", "suspend",
]


class HandCraftedFeatures(BaseEstimator, TransformerMixin):
    """Extracts structural / heuristic phishing signals from raw email text."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for text in X:
            rows.append(self._extract(text))
        return np.array(rows, dtype=float)

    def _extract(self, text: str):
        text_lower = text.lower()
        urls = URL_REGEX.findall(text)

        num_urls = len(urls)
        num_ip_urls = len(IP_URL_REGEX.findall(text))
        num_shortened = sum(
            1 for u in urls if any(s in u for s in SHORTENER_DOMAINS)
        )
        # suspicious TLDs commonly abused in phishing campaigns
        suspicious_tlds = [".tk", ".ml", ".xyz", ".top", ".club", ".buzz", ".info"]
        num_suspicious_tld = sum(
            1 for u in urls if any(u.lower().endswith(t) or t + "/" in u.lower() for t in suspicious_tlds)
        )

        keyword_count = sum(text_lower.count(k) for k in SUSPICIOUS_KEYWORDS)
        urgency_count = sum(text_lower.count(k) for k in URGENCY_WORDS)

        num_exclamations = text.count("!")
        num_words = max(len(text.split()), 1)
        has_html_tags = 1.0 if re.search(r"<[^>]+>", text) else 0.0
        contains_at_symbol_in_url = 1.0 if "@" in "".join(urls) else 0.0
        upper_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)

        return [
            num_urls,
            num_ip_urls,
            num_shortened,
            num_suspicious_tld,
            keyword_count,
            urgency_count,
            num_exclamations,
            keyword_count / num_words,       # keyword density
            has_html_tags,
            contains_at_symbol_in_url,
            upper_ratio,
        ]

    def get_feature_names(self):
        return [
            "num_urls", "num_ip_urls", "num_shortened_urls", "num_suspicious_tld",
            "suspicious_keyword_count", "urgency_word_count", "num_exclamations",
            "keyword_density", "has_html_tags", "at_symbol_in_url", "upper_case_ratio",
        ]


def build_feature_pipeline(max_tfidf_features: int = 500):
    """Returns (tfidf_vectorizer, hand_crafted_extractor) - fit separately
    so we can combine sparse + dense matrices with hstack."""
    tfidf = TfidfVectorizer(
        max_features=max_tfidf_features,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
    )
    hand_crafted = HandCraftedFeatures()
    return tfidf, hand_crafted


def build_feature_matrix(texts, tfidf: TfidfVectorizer, hand_crafted: HandCraftedFeatures, fit=False):
    """Combine TF-IDF sparse matrix with hand-crafted dense features into
    one sparse matrix."""
    if fit:
        tfidf_matrix = tfidf.fit_transform(texts)
    else:
        tfidf_matrix = tfidf.transform(texts)

    hc_matrix = csr_matrix(hand_crafted.transform(texts))
    combined = hstack([tfidf_matrix, hc_matrix]).tocsr()
    return combined


def get_all_feature_names(tfidf: TfidfVectorizer, hand_crafted: HandCraftedFeatures):
    return list(tfidf.get_feature_names_out()) + hand_crafted.get_feature_names()

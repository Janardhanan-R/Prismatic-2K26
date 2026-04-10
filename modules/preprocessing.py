"""Preprocessing module for cleaning unstructured input text."""

import re

# Keep editable for future expansion.
STOPWORDS = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "with",
    "and",
    "or",
    "to",
    "for",
}


def normalize_text(text):
    """Normalize raw text by lowering case and removing noise."""
    if text is None:
        return ""

    normalized = str(text).lower()
    normalized = re.sub(r"[^\w\s]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def tokenize(text):
    """Split normalized text into tokens."""
    if not text:
        return []
    return text.split()


def remove_stopwords(tokens):
    """Remove common stopwords from token list."""
    if not tokens:
        return []
    return [token for token in tokens if token not in STOPWORDS]


def extract_keywords(tokens):
    """Extract unique meaningful keywords using simple frequency filtering."""
    if not tokens:
        return []

    filtered_tokens = [
        token for token in tokens if token not in STOPWORDS and len(token) >= 3
    ]

    frequency = {}
    for token in filtered_tokens:
        frequency[token] = frequency.get(token, 0) + 1

    unique_keywords = []
    seen = set()
    for token in filtered_tokens:
        if frequency[token] > 0 and token not in seen:
            unique_keywords.append(token)
            seen.add(token)

    return unique_keywords


def preprocess_text(text, debug=False):
    """Run preprocessing pipeline and return tokens, clean tokens, and keywords."""
    normalized_text = normalize_text(text)
    tokens = tokenize(normalized_text)
    clean_tokens = remove_stopwords(tokens)
    keywords = extract_keywords(tokens)

    if debug:
        print("Tokens:", tokens)
        print("Clean Tokens:", clean_tokens)
        print("Keywords:", keywords)

    return {
        "tokens": tokens,
        "clean_tokens": clean_tokens,
        "keywords": keywords,
    }

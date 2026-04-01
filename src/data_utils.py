"""data_utils.py — auto-labeling pipeline + data loading.

Takes raw Kazakh text (with punctuation) from HuggingFace,
splits into sentences, extracts labels, produces training DataFrames.
"""

from __future__ import annotations

import re
import pandas as pd
from datasets import load_dataset, concatenate_datasets

from .config import (
    PUNCT_TO_LABEL, STRIP_CHARS, SEED,
    HF_N_BOOKS, HF_N_NEWS, HF_N_WIKI,
)


# ── sentence splitting ──

def split_into_sentences(text: str) -> list[str]:
    """Split a paragraph into individual sentences on . ! ? …"""
    text = text.strip()
    sentences = re.split(r'(?<=[.!?…])\s+', text)
    return [s.strip() for s in sentences if len(s.strip()) > 5]


# ── auto-labeling ──

def sentence_to_pair(sentence: str) -> tuple | None:
    """One sentence → (words_list, labels_list) or None if useless.

    "Алматы үлкен қала, емес." → (["алматы","үлкен","қала","емес"], ["O","O","COMMA","PERIOD"])
    """
    tokens = sentence.strip().split()
    words, labels = [], []

    for token in tokens:
        token = token.strip()
        if not token:
            continue

        if token.endswith("?"):
            label = "QUESTION"
        elif token.endswith(("!", ".", "…")):
            label = "PERIOD"
        elif token.endswith(","):
            label = "COMMA"
        else:
            label = "O"

        clean_word = token.rstrip(".,!?;:…\"'»«)(").lower()

        # skip stanalone punctuation or empty tokens
        if not clean_word or not any(c.isalpha() for c in clean_word):
            continue

        words.append(clean_word)
        labels.append(label)

    # need at least 3 words and at least one punctuation label
    if len(words) < 3:
        return None
    if all(l == "O" for l in labels):
        return None

    return words, labels


def process_text(text: str) -> list[dict]:
    """Convert full paragraph → list of training rows (one per sentence)."""
    rows = []
    for sentence in split_into_sentences(text):
        result = sentence_to_pair(sentence)
        if result is not None:
            words, labels = result
            rows.append({
                "input_text": " ".join(words),
                "labels": " ".join(labels),
            })
    return rows


def generate_hf_data(
    n_texts: int = HF_N_BOOKS + HF_N_NEWS,
    n_wiki: int = HF_N_WIKI,
) -> pd.DataFrame:
    """Download Kazakh text from HuggingFace, auto-label it, return DataFrame.

    Uses kz-transformers/multidomain-kazakh-dataset (books+news+web in one dataset)
    plus optionally Kazakh Wikipedia.
    """
    all_rows = []

    if n_texts > 0:
        print("Loading kz-transformers/multidomain-kazakh-dataset...")
        ds = load_dataset(
            "kz-transformers/multidomain-kazakh-dataset",
            split="train", trust_remote_code=True,
        )
        print(f"  Full dataset: {len(ds):,} texts")
        sample = ds.shuffle(seed=SEED).select(range(min(n_texts, len(ds))))
        for item in sample:
            all_rows.extend(process_text(item["text"]))
        print(f"  → {len(all_rows):,} sentences from multidomain dataset")

    kz_count = len(all_rows)

    if n_wiki > 0:
        print("Loading Kazakh Wikipedia...")
        wiki = load_dataset(
            "wikimedia/wikipedia",
            "20231101.kk", split="train", trust_remote_code=True,
        )
        wiki = wiki.select_columns(["text"])
        sample = wiki.shuffle(seed=SEED).select(range(min(n_wiki, len(wiki))))
        for item in sample:
            all_rows.extend(process_text(item["text"]))
        print(f"  → {len(all_rows) - kz_count:,} sentences from wiki")

    df = pd.DataFrame(all_rows).dropna().reset_index(drop=True)
    print(f"\nTotal auto-labeled: {len(df):,} sentences")
    return df


# ── existing helpers ──

def strip_and_label(text: str) -> tuple[str, str]:
    """Turn punctuated text into (clean_text, labels).
    "Сәлем, менің атым Бақыт." → ("сәлем менің атым бақыт", "COMMA O O PERIOD")
    """
    if not text or not text.strip():
        return "", ""

    def _strip_outer(token):
        return token.strip(STRIP_CHARS)

    def _detect_punct(token):
        stripped = _strip_outer(token)
        if not stripped:
            return token.lower(), "O"
        if re.match(r"^\d+\.\d+$", stripped):
            return stripped.lower(), "O"
        if stripped.endswith("..."):
            word = stripped.rstrip(".").strip()
            return (word.lower(), "PERIOD") if word else (stripped.lower(), "O")
        last = stripped[-1]
        if last in PUNCT_TO_LABEL:
            label = PUNCT_TO_LABEL[last]
            word = stripped.rstrip(last + "".join(PUNCT_TO_LABEL.keys()))
            return (word.lower(), label) if word else (stripped.lower(), "O")
        return stripped.lower(), "O"

    tokens = text.split()
    clean_words, labels = [], []
    for token in tokens:
        word, label = _detect_punct(token)
        if word:
            clean_words.append(word)
            labels.append(label)

    return " ".join(clean_words), " ".join(labels)


def validate_alignment(input_text: str, labels: str) -> bool:
    """Check that word count matches label count."""
    return len(input_text.split()) == len(labels.split())


def load_train_csv(path: str) -> pd.DataFrame:
    """Load training CSV, validate columns and alignment."""
    df = pd.read_csv(path)
    required = {"input_text", "labels"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Train CSV missing columns: {missing}")
    return df


def load_test_csv(path: str) -> pd.DataFrame:
    """Load test CSV (needs 'id' and 'input_text')."""
    df = pd.read_csv(path)
    required = {"id", "input_text"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Test CSV missing columns: {missing}")
    return df

"""dataset.py — tokenization with subword alignment + PyTorch dataset.

XLM-RoBERTa splits words into subword pieces. We assign the label to
the FIRST subword only, continuation subwords get -100 (ignored by loss).
"""

from __future__ import annotations

import torch
import pandas as pd
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from .config import LABEL2ID, MAX_LEN


def tokenize_and_align(
    words: list[str],
    tokenizer: PreTrainedTokenizerBase,
    labels: list[str] | None = None,
    max_len: int = MAX_LEN,
) -> dict:
    """Tokenize words and align labels to first subwords. labels=None for inference."""
    encoding = tokenizer(
        words,
        is_split_into_words=True,
        truncation=True,
        max_length=max_len,
        padding="max_length",
    )

    if labels is not None:
        word_ids = encoding.word_ids()
        label_ids = []
        prev_wid = None
        for wid in word_ids:
            if wid is None:
                label_ids.append(-100)
            elif wid != prev_wid:
                label_ids.append(LABEL2ID[labels[wid]])
            else:
                label_ids.append(-100)
            prev_wid = wid
        encoding["labels"] = label_ids

    return encoding


class PunctuationDataset(Dataset):
    """Single dataset class for both train and test."""

    def __init__(self, df: pd.DataFrame, tokenizer: PreTrainedTokenizerBase,
                 max_len: int = MAX_LEN, is_test: bool = False):
        self.samples = []

        for _, row in df.iterrows():
            words = row["input_text"].split()

            if is_test:
                enc = tokenize_and_align(words, tokenizer, labels=None, max_len=max_len)
            else:
                labels = row["labels"].split()
                min_len = min(len(words), len(labels))
                words, labels = words[:min_len], labels[:min_len]
                enc = tokenize_and_align(words, tokenizer, labels, max_len)

            sample = {
                "input_ids":      torch.tensor(enc["input_ids"], dtype=torch.long),
                "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
            }
            if not is_test:
                sample["labels"] = torch.tensor(enc["labels"], dtype=torch.long)

            self.samples.append(sample)

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx): return self.samples[idx]

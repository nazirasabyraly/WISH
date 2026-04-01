# Kazakh Punctuation Restoration — Full Solution Guide
### Model: `FacebookAI/xlm-roberta-large` · Task: Token Classification · Metric: Macro F1

---

## Table of Contents
1. [Problem Summary](#1-problem-summary)
2. [Environment Setup](#2-environment-setup)
3. [Data Loading & Exploration](#3-data-loading--exploration)
4. [Label Schema](#4-label-schema)
5. [Tokenizer & Subword Alignment](#5-tokenizer--subword-alignment)
6. [Dataset Construction](#6-dataset-construction)
7. [Model Setup](#7-model-setup)
8. [Weighted Loss](#8-weighted-loss)
9. [Training](#9-training)
10. [Evaluation](#10-evaluation)
11. [Inference & Submission](#11-inference--submission)
12. [Tips & Common Mistakes](#12-tips--common-mistakes)

---

## 1. Problem Summary

Given a sequence of **lowercase, punctuation-stripped Kazakh words**, predict one punctuation label per word:

| Label | Meaning | Example |
|-------|---------|---------|
| `O` | No punctuation | most words |
| `COMMA` | Comma follows | `сәлем` → `сәлем,` |
| `PERIOD` | Period follows (sentence end) | `бақыт` → `бақыт.` |
| `QUESTION` | Question mark follows | `қалай` → `қалай?` |

> **Note:** Exclamation marks are mapped to `PERIOD`.  
> **Scoring:** Macro F1 over `{COMMA, PERIOD, QUESTION}` only — `O` is excluded.  
> A model that predicts all-O scores **0.000**.

---

## 2. Environment Setup

```python
# Install dependencies (Kaggle already has most of these)
!pip install transformers datasets seqeval -q

import os
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification,
)
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

# Reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")
```

---

## 3. Data Loading & Exploration

```python
# Load competition data
train_df = pd.read_csv("/kaggle/input/<competition>/train.csv")
test_df  = pd.read_csv("/kaggle/input/<competition>/test.csv")

# Expected columns: 'input_text', 'labels' (train) / 'input_text' (test)
print(train_df.head())
print(f"Train size: {len(train_df)} | Test size: {len(test_df)}")

# Quick label distribution check
from collections import Counter

all_labels = []
for row in train_df["labels"]:
    all_labels.extend(row.split())

counter = Counter(all_labels)
total = sum(counter.values())
for label, count in counter.most_common():
    print(f"  {label:10s}  {count:7d}  ({100*count/total:.1f}%)")
```

> Expected: ~85% `O`, ~10% `PERIOD`, ~4% `COMMA`, ~1% `QUESTION`.  
> This class imbalance is **why weighted loss matters**.

---

## 4. Label Schema

```python
LABEL_LIST  = ["O", "COMMA", "PERIOD", "QUESTION"]
LABEL2ID    = {l: i for i, l in enumerate(LABEL_LIST)}
ID2LABEL    = {i: l for i, l in enumerate(LABEL_LIST)}
NUM_LABELS  = len(LABEL_LIST)

# Labels scored by the competition (O is excluded)
SCORED_LABELS = ["COMMA", "PERIOD", "QUESTION"]
```

---

## 5. Tokenizer & Subword Alignment

XLM-RoBERTa uses **SentencePiece subword tokenization** — one word can split into multiple tokens.  
We keep only the **first subword** label; all continuation subwords are masked with `-100`.

```
Word:       ["сәлем",  "менің"]
Subwords:   ["▁сәлем", "▁мен", "ің"]
Labels:     [ COMMA,    O,      -100 ]
                        ↑ first subword gets the label
                                 ↑ continuation → ignored by loss
```

```python
MODEL_NAME = "FacebookAI/xlm-roberta-large"
MAX_LEN    = 128

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def tokenize_and_align(words: list[str], labels: list[str] | None = None):
    """
    Tokenize a list of words and align labels to the first subword of each word.
    If labels is None (inference), only return input_ids, attention_mask.
    """
    encoding = tokenizer(
        words,
        is_split_into_words=True,
        truncation=True,
        max_length=MAX_LEN,
        padding="max_length",
    )

    if labels is not None:
        word_ids  = encoding.word_ids()
        label_ids = []
        prev_wid  = None

        for wid in word_ids:
            if wid is None:
                label_ids.append(-100)                    # [CLS] / [SEP] / [PAD]
            elif wid != prev_wid:
                label_ids.append(LABEL2ID[labels[wid]])  # first subword of word wid
            else:
                label_ids.append(-100)                    # continuation subword
            prev_wid = wid

        encoding["labels"] = label_ids

    return encoding
```

---

## 6. Dataset Construction

```python
class PunctuationDataset(Dataset):
    def __init__(self, df: pd.DataFrame, is_test: bool = False):
        self.samples  = []
        self.is_test  = is_test

        for _, row in df.iterrows():
            words = row["input_text"].split()

            if is_test:
                enc = tokenize_and_align(words, labels=None)
            else:
                labels = row["labels"].split()
                # Safety: truncate labels to match words (rare edge case)
                labels = labels[:len(words)]
                words  = words[:len(labels)]
                enc    = tokenize_and_align(words, labels)

            self.samples.append({
                "input_ids":      torch.tensor(enc["input_ids"],      dtype=torch.long),
                "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
                **({"labels": torch.tensor(enc["labels"], dtype=torch.long)}
                   if not is_test else {}),
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


# Train / validation split
train_data, val_data = train_test_split(train_df, test_size=0.1, random_state=SEED)
train_data = train_data.reset_index(drop=True)
val_data   = val_data.reset_index(drop=True)

train_dataset = PunctuationDataset(train_data)
val_dataset   = PunctuationDataset(val_data)
test_dataset  = PunctuationDataset(test_df, is_test=True)

print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")
```

---

## 7. Model Setup

```python
model = AutoModelForTokenClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS,
    id2label=ID2LABEL,
    label2id=LABEL2ID,
    ignore_mismatched_sizes=True,   # classification head is re-initialized
)
model.to(DEVICE)

# Rough parameter count
total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params / 1e6:.1f}M")
# xlm-roberta-large ≈ 560M parameters
```

---

## 8. Weighted Loss

Because `COMMA` and `QUESTION` are rare, the default cross-entropy under-fits them.  
We override the Trainer's loss with **inverse-frequency class weights**.

```python
class WeightedTrainer(Trainer):
    """Custom Trainer with weighted cross-entropy loss."""

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits  = outputs.logits                      # (batch, seq_len, num_labels)

        # Weights: O gets low weight; rare punctuation gets high weight
        # Tune these based on your label distribution
        weights = torch.tensor(
            [0.05, 2.5, 1.5, 4.0],   # O, COMMA, PERIOD, QUESTION
            dtype=torch.float,
            device=logits.device,
        )

        loss_fn = nn.CrossEntropyLoss(weight=weights, ignore_index=-100)
        loss    = loss_fn(
            logits.view(-1, self.model.config.num_labels),
            labels.view(-1),
        )

        return (loss, outputs) if return_outputs else loss
```

---

## 9. Training

```python
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)       # (batch, seq_len)

    y_true, y_pred = [], []
    for pred_row, label_row in zip(preds, labels):
        for p, l in zip(pred_row, label_row):
            if l != -100:                    # skip padding / subword continuations
                y_true.append(ID2LABEL[l])
                y_pred.append(ID2LABEL[p])

    macro_f1 = f1_score(
        y_true, y_pred,
        labels=SCORED_LABELS,
        average="macro",
        zero_division=0,
    )

    # Per-class breakdown for debugging
    per_class = f1_score(
        y_true, y_pred,
        labels=SCORED_LABELS,
        average=None,
        zero_division=0,
    )

    return {
        "macro_f1":    macro_f1,
        "f1_comma":    per_class[0],
        "f1_period":   per_class[1],
        "f1_question": per_class[2],
    }


training_args = TrainingArguments(
    output_dir              = "./xlmr_punct",
    num_train_epochs        = 5,
    per_device_train_batch_size = 16,
    per_device_eval_batch_size  = 32,
    learning_rate           = 2e-5,
    weight_decay            = 0.01,
    warmup_ratio            = 0.1,
    lr_scheduler_type       = "cosine",
    evaluation_strategy     = "epoch",
    save_strategy           = "epoch",
    load_best_model_at_end  = True,
    metric_for_best_model   = "macro_f1",
    greater_is_better       = True,
    fp16                    = True,           # Kaggle T4/P100 supports FP16
    logging_steps           = 100,
    report_to               = "none",
    seed                    = SEED,
)

data_collator = DataCollatorForTokenClassification(tokenizer, pad_to_multiple_of=8)

trainer = WeightedTrainer(
    model           = model,
    args            = training_args,
    train_dataset   = train_dataset,
    eval_dataset    = val_dataset,
    tokenizer       = tokenizer,
    data_collator   = data_collator,
    compute_metrics = compute_metrics,
)

trainer.train()
```

---

## 10. Evaluation

```python
# Full validation report
results = trainer.evaluate()
print(f"\nValidation Macro F1 : {results['eval_macro_f1']:.4f}")
print(f"  COMMA    F1 : {results['eval_f1_comma']:.4f}")
print(f"  PERIOD   F1 : {results['eval_f1_period']:.4f}")
print(f"  QUESTION F1 : {results['eval_f1_question']:.4f}")
```

---

## 11. Inference & Submission

```python
def predict_row(input_text: str) -> list[str]:
    """Return one label per whitespace-split word."""
    words = input_text.split()
    enc   = tokenizer(
        words,
        is_split_into_words=True,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LEN,
    ).to(DEVICE)

    model.eval()
    with torch.no_grad():
        logits   = model(**enc).logits          # (1, seq_len, num_labels)
    preds    = logits.argmax(-1)[0].cpu().numpy()
    word_ids = enc.word_ids(batch_index=0)

    result, seen = [], set()
    for idx, wid in enumerate(word_ids):
        if wid is not None and wid not in seen:
            result.append(ID2LABEL[preds[idx]])
            seen.add(wid)

    return result   # len == len(words)


# Build submission
predictions = []
for text in test_df["input_text"]:
    labels = predict_row(text)
    predictions.append(" ".join(labels))

submission = pd.DataFrame({
    "id":     test_df["id"],
    "labels": predictions,
})
submission.to_csv("submission.csv", index=False)
print(submission.head())
```

---

## 12. Tips & Common Mistakes

| # | Topic | What to do |
|---|-------|------------|
| 1 | **All-O trap** | If your val Macro F1 is 0.0, your weighted loss weights need increasing for COMMA/QUESTION |
| 2 | **Subword mismatch** | Always use `is_split_into_words=True` — never tokenize the whole sentence as a string |
| 3 | **Label length** | Ensure `len(words) == len(labels)` before tokenization — strip/align if needed |
| 4 | **OOM on Kaggle** | Use `per_device_train_batch_size=8` + `gradient_accumulation_steps=2` to simulate batch 16 |
| 5 | **FP16 NaN loss** | If loss becomes NaN with FP16, switch to `bf16=True` or disable FP16 |
| 6 | **QUESTION is rare** | Increase its class weight to 5.0 or 6.0 if recall stays low |
| 7 | **Longer context** | Try `MAX_LEN=256` — sentence boundaries may span many tokens |
| 8 | **Ensemble** | Train `xlm-roberta-base` as a second model and average softmax outputs |

---

### Model Card

| Property | Value |
|----------|-------|
| Model | `FacebookAI/xlm-roberta-large` |
| Task | Token Classification |
| Languages | 100 languages incl. Kazakh |
| Parameters | ~560M |
| Fine-tune time | ~45 min on Kaggle T4 (5 epochs) |
| Expected Macro F1 | 0.70 – 0.85 (depends on data size) |

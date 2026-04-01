# Full Pipeline: Kazakh Punctuation Restoration
### Find Text → Auto-Label → Fine-Tune KazNERD → Submit

---

## The 3-Line Summary

```
1. Download raw Kazakh text from HuggingFace (already has punctuation)
2. Strip punctuation → auto-generate labels (no human needed)
3. Fine-tune KazNERD backbone on your new data + competition data → submit
```

That's it. Every section below is just making one of these steps production-ready.

---

## Table of Contents
1. [Setup](#1-setup)
2. [Download Kazakh Text](#2-download-kazakh-text)
3. [Auto-Generate Labels](#3-auto-generate-labels)
4. [Combine With Competition Data](#4-combine-with-competition-data) the @train_example.csv in povided_data folder
5. [Tokenize & Build Dataset](#5-tokenize--build-dataset)
6. [Load KazNERD Model](#6-load-kaznerd-model)
7. [Weighted Loss Trainer](#7-weighted-loss-trainer)
8. [Train](#8-train)
9. [Evaluate](#9-evaluate)
10. [Inference & Submission](#10-inference--submission)
11. [Kaggle Notebook Structure](#11-kaggle-notebook-structure)

---

## 1. Setup

```python
# ── Install ────────────────────────────────────────────────────────────────
!pip install transformers datasets -q

# ── Imports ────────────────────────────────────────────────────────────────
import re, os
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset
from datasets import load_dataset, concatenate_datasets
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification,
)
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from collections import Counter

# ── Constants ──────────────────────────────────────────────────────────────
MODEL_NAME    = "yeshpanovrustem/xlm-roberta-large-kaznerd"
MAX_LEN       = 128
SEED          = 42
LABEL_LIST    = ["O", "COMMA", "PERIOD", "QUESTION"]
LABEL2ID      = {l: i for i, l in enumerate(LABEL_LIST)}
ID2LABEL      = {i: l for i, l in enumerate(LABEL_LIST)}
SCORED_LABELS = ["COMMA", "PERIOD", "QUESTION"]
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(SEED)
np.random.seed(SEED)
print(f"Device: {DEVICE}")
```

---

## 2. Download Kazakh Text

You need text that **already has punctuation in it** — so you can reverse-engineer the labels.
These three sources together give you the best coverage of Kazakh writing styles.

```python
# ── Source 1: Kazakh Books ─────────────────────────────────────────────────
# Formal literary sentences — best for COMMA patterns
print("Loading Kazakh books...")
books_raw = load_dataset(
    "kz-transformers/multidomain-kazakh-dataset",
    "kazakhBooks",
    split="train",
    trust_remote_code=True,
)
print(f"  Books: {len(books_raw):,} texts")

# ── Source 2: Kazakh News ──────────────────────────────────────────────────
# Journalistic style — good PERIOD and QUESTION patterns
print("Loading Kazakh news...")
news_raw = load_dataset(
    "kz-transformers/multidomain-kazakh-dataset",
    "kazakhNews",
    split="train",
    trust_remote_code=True,
)
print(f"  News: {len(news_raw):,} texts")

# ── Source 3: Kazakh Wikipedia ─────────────────────────────────────────────
# Encyclopedic, clean, well-structured sentences
print("Loading Kazakh Wikipedia...")
wiki_raw = load_dataset(
    "wikimedia/wikipedia",
    "20231101.kk",
    split="train",
    trust_remote_code=True,
)
# Wikipedia has many columns — keep only 'text'
wiki_raw = wiki_raw.select_columns(["text"])
print(f"  Wikipedia: {len(wiki_raw):,} articles")
```

---

## 3. Auto-Generate Labels

This is the core insight. Every Kazakh text in these datasets looks like:

```
"Алматы үлкен қала. Онда көп адам тұрады, солтүстікте емес."
```

It already has commas, periods, and question marks. You just need to:
- Read each word
- Check if it ends with punctuation
- Record that as the label
- Strip the punctuation from the word

```python
# ── Step 3a: Sentence Splitter ─────────────────────────────────────────────
def split_into_sentences(text: str) -> list[str]:
    """
    Split a long paragraph into individual sentences.
    Splits on  .  !  ?  …  followed by space or end of string.
    """
    text = text.strip()
    # Split after sentence-ending punctuation
    sentences = re.split(r'(?<=[.!?…])\s+', text)
    # Filter out very short or empty sentences
    return [s.strip() for s in sentences if len(s.strip()) > 5]


# ── Step 3b: Single Sentence → (words, labels) ────────────────────────────
def sentence_to_pair(sentence: str) -> tuple | None:
    """
    Convert one sentence with punctuation into (words, labels).

    Input:  "Алматы үлкен қала, солтүстікте емес."
    Output: (["алматы","үлкен","қала","солтүстікте","емес"],
              ["O",     "O",    "COMMA","O",          "PERIOD"])
    """
    tokens = sentence.strip().split()
    words, labels = [], []

    for token in tokens:
        token = token.strip()
        if not token:
            continue

        # Determine label from trailing punctuation
        if token.endswith("?"):
            label = "QUESTION"
        elif token.endswith(("!", ".", "…")):
            label = "PERIOD"
        elif token.endswith(","):
            label = "COMMA"
        else:
            label = "O"

        # Strip ALL trailing punctuation from the word
        clean_word = token.rstrip(".,!?;:…\"'»«)(").lower()

        # Skip if cleaning left nothing (e.g. standalone punctuation marks)
        if not clean_word or not any(c.isalpha() for c in clean_word):
            continue

        words.append(clean_word)
        labels.append(label)

    # Need at least 3 words and at least one non-O label to be useful
    if len(words) < 3:
        return None
    if all(l == "O" for l in labels):
        return None

    return words, labels


# ── Step 3c: Process a Full Text ───────────────────────────────────────────
def process_text(text: str) -> list[dict]:
    """
    Convert one raw text (paragraph/article) into multiple training rows.
    Each row = one sentence = one entry in your DataFrame.
    """
    rows = []
    for sentence in split_into_sentences(text):
        result = sentence_to_pair(sentence)
        if result is not None:
            words, labels = result
            rows.append({
                "input_text": " ".join(words),
                "labels":     " ".join(labels),
            })
    return rows


# ── Step 3d: Run on All Sources ────────────────────────────────────────────
# On Kaggle free GPU: sample to keep training time reasonable
# Increase these numbers if you have more time / Kaggle GPU quota
N_BOOKS = 100_000   # ~200k–400k sentences
N_NEWS  = 100_000   # ~200k–400k sentences
N_WIKI  =  50_000   # ~150k–300k sentences

print("Processing books...")
books_sample = books_raw.shuffle(seed=SEED).select(range(min(N_BOOKS, len(books_raw))))
book_rows = []
for item in books_sample:
    book_rows.extend(process_text(item["text"]))
print(f"  → {len(book_rows):,} training sentences")

print("Processing news...")
news_sample = news_raw.shuffle(seed=SEED).select(range(min(N_NEWS, len(news_raw))))
news_rows = []
for item in news_sample:
    news_rows.extend(process_text(item["text"]))
print(f"  → {len(news_rows):,} training sentences")

print("Processing Wikipedia...")
wiki_sample = wiki_raw.shuffle(seed=SEED).select(range(min(N_WIKI, len(wiki_raw))))
wiki_rows = []
for item in wiki_sample:
    wiki_rows.extend(process_text(item["text"]))
print(f"  → {len(wiki_rows):,} training sentences")

# Combine all auto-labeled data
extra_df = pd.DataFrame(book_rows + news_rows + wiki_rows)
extra_df  = extra_df.dropna().reset_index(drop=True)
print(f"\nTotal auto-labeled sentences: {len(extra_df):,}")
```

### Sanity Check — Always Run This

```python
# Look at a few examples to make sure labeling is correct
for i in range(5):
    words  = extra_df.iloc[i]["input_text"].split()
    labels = extra_df.iloc[i]["labels"].split()
    print(f"\nExample {i+1}:")
    for w, l in zip(words, labels):
        marker = f"  ← {l}" if l != "O" else ""
        print(f"  {w}{marker}")

# Check label distribution
all_labels = []
for row in extra_df["labels"]:
    all_labels.extend(row.split())
counter = Counter(all_labels)
total = sum(counter.values())
print("\nLabel distribution in auto-labeled data:")
for label, count in counter.most_common():
    print(f"  {label:10s}  {count:8,}  ({100*count/total:.1f}%)")
```

Expected output:
```
O           ~85%    ← normal, most words have no punctuation
PERIOD      ~10%    ← sentence ends
COMMA       ~ 4%    ← mid-sentence pauses
QUESTION    ~ 1%    ← question sentences
```

---

## 4. Combine With Competition Data

```python
# ── Load competition data ──────────────────────────────────────────────────
comp_train = pd.read_csv("/kaggle/input/<competition>/train.csv")
comp_test  = pd.read_csv("/kaggle/input/<competition>/test.csv")

print(f"Competition train: {len(comp_train):,} rows")
print(f"Auto-labeled data: {len(extra_df):,} rows")

# ── Combine ────────────────────────────────────────────────────────────────
# Keep the competition data separate for validation
# Only add extra_df to training — never to validation/test

combined_train = pd.concat([comp_train, extra_df], ignore_index=True)
combined_train = combined_train.sample(frac=1, random_state=SEED).reset_index(drop=True)

print(f"Combined training set: {len(combined_train):,} rows")

# ── Split competition data for validation ──────────────────────────────────
# Validate ONLY on competition-style data (not auto-labeled)
# This gives you an honest score that matches the leaderboard
comp_tr, comp_val = train_test_split(comp_train, test_size=0.1, random_state=SEED)
comp_tr  = comp_tr.reset_index(drop=True)
comp_val = comp_val.reset_index(drop=True)

# Final training set = competition training + all auto-labeled
final_train = pd.concat([comp_tr, extra_df], ignore_index=True)
final_train = final_train.sample(frac=1, random_state=SEED).reset_index(drop=True)

print(f"\nFinal train: {len(final_train):,} | Val: {len(comp_val):,} | Test: {len(comp_test):,}")
```

---

## 5. Tokenize & Build Dataset

```python
# ── Load tokenizer ─────────────────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


# ── Subword alignment ──────────────────────────────────────────────────────
def tokenize_and_align(words: list[str], labels: list[str] | None = None):
    """
    Tokenize word list and align labels to first subword of each word.
    Subsequent subwords get label -100 (ignored by loss).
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
                label_ids.append(-100)
            elif wid != prev_wid:
                label_ids.append(LABEL2ID[labels[wid]])
            else:
                label_ids.append(-100)
            prev_wid = wid
        encoding["labels"] = label_ids

    return encoding


# ── PyTorch Dataset ────────────────────────────────────────────────────────
class PunctuationDataset(Dataset):
    def __init__(self, df: pd.DataFrame, is_test: bool = False):
        self.samples = []
        self.is_test = is_test

        for _, row in df.iterrows():
            words = row["input_text"].split()

            if is_test:
                enc = tokenize_and_align(words)
            else:
                labels = row["labels"].split()
                # Align lengths (safety guard)
                min_len = min(len(words), len(labels))
                words, labels = words[:min_len], labels[:min_len]
                enc = tokenize_and_align(words, labels)

            sample = {
                "input_ids":      torch.tensor(enc["input_ids"],      dtype=torch.long),
                "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
            }
            if not is_test:
                sample["labels"] = torch.tensor(enc["labels"], dtype=torch.long)

            self.samples.append(sample)

    def __len__(self):  return len(self.samples)
    def __getitem__(self, idx):  return self.samples[idx]


# Build datasets
train_dataset = PunctuationDataset(final_train)
val_dataset   = PunctuationDataset(comp_val)
test_dataset  = PunctuationDataset(comp_test, is_test=True)

print(f"Train: {len(train_dataset):,}  Val: {len(val_dataset):,}  Test: {len(test_dataset):,}")
```

---

## 6. Load KazNERD Model

This is the key step. You load the **KazNERD model** (already understands Kazakh deeply)
and replace its NER head with a fresh 4-label punctuation head.

```python
model = AutoModelForTokenClassification.from_pretrained(
    MODEL_NAME,
    num_labels=4,                   # O, COMMA, PERIOD, QUESTION
    id2label=ID2LABEL,
    label2id=LABEL2ID,
    ignore_mismatched_sizes=True,   # ← throws away old NER head, keeps backbone
)
model.to(DEVICE)

total = sum(p.numel() for p in model.parameters())
print(f"Parameters: {total/1e6:.0f}M")
# Expected: ~560M (xlm-roberta-large backbone)
```

### What `ignore_mismatched_sizes=True` Does

```
KazNERD model on disk:
  backbone (560M params)   ← KEPT — this is the Kazakh understanding
  NER head (~25 labels)    ← THROWN AWAY

New model in memory:
  backbone (560M params)   ← loaded from KazNERD checkpoint
  Punct head (4 labels)    ← randomly initialized, will be trained
```

---

## 7. Weighted Loss Trainer

COMMA and QUESTION are rare — without weighting, the model ignores them and scores 0.

```python
class WeightedTrainer(Trainer):
    """Trainer with inverse-frequency class weights."""

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels  = inputs.pop("labels")
        outputs = model(**inputs)
        logits  = outputs.logits          # (batch, seq_len, 4)

        # Weights: [O,  COMMA, PERIOD, QUESTION]
        # O is ~85% of data — give it very low weight
        # QUESTION is ~1%   — give it highest weight
        weights = torch.tensor(
            [0.05, 2.5, 1.5, 5.0],
            dtype=torch.float,
            device=logits.device,
        )

        loss = nn.CrossEntropyLoss(weight=weights, ignore_index=-100)(
            logits.view(-1, self.model.config.num_labels),
            labels.view(-1),
        )

        return (loss, outputs) if return_outputs else loss
```

---

## 8. Train

```python
# ── Metrics ────────────────────────────────────────────────────────────────
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    y_true, y_pred = [], []
    for pred_row, label_row in zip(preds, labels):
        for p, l in zip(pred_row, label_row):
            if l != -100:
                y_true.append(ID2LABEL[l])
                y_pred.append(ID2LABEL[p])

    macro = f1_score(y_true, y_pred, labels=SCORED_LABELS, average="macro",  zero_division=0)
    per   = f1_score(y_true, y_pred, labels=SCORED_LABELS, average=None,     zero_division=0)

    return {
        "macro_f1":    macro,
        "f1_comma":    per[0],
        "f1_period":   per[1],
        "f1_question": per[2],
    }


# ── Training Arguments ─────────────────────────────────────────────────────
args = TrainingArguments(
    output_dir                  = "./kaznerd_punct",
    num_train_epochs            = 5,
    per_device_train_batch_size = 16,
    per_device_eval_batch_size  = 32,
    gradient_accumulation_steps = 1,    # increase to 2 if OOM
    learning_rate               = 2e-5,
    weight_decay                = 0.01,
    warmup_ratio                = 0.1,
    lr_scheduler_type           = "cosine",
    evaluation_strategy         = "epoch",
    save_strategy               = "epoch",
    load_best_model_at_end      = True,
    metric_for_best_model       = "macro_f1",
    greater_is_better           = True,
    fp16                        = True,
    logging_steps               = 200,
    report_to                   = "none",
    seed                        = SEED,
)

# ── Launch ─────────────────────────────────────────────────────────────────
trainer = WeightedTrainer(
    model           = model,
    args            = args,
    train_dataset   = train_dataset,
    eval_dataset    = val_dataset,
    tokenizer       = tokenizer,
    data_collator   = DataCollatorForTokenClassification(tokenizer, pad_to_multiple_of=8),
    compute_metrics = compute_metrics,
)

trainer.train()
```

---

## 9. Evaluate

```python
results = trainer.evaluate()

print("=" * 45)
print(f"  Macro F1   : {results['eval_macro_f1']:.4f}  ← competition score")
print("-" * 45)
print(f"  COMMA    F1: {results['eval_f1_comma']:.4f}")
print(f"  PERIOD   F1: {results['eval_f1_period']:.4f}")
print(f"  QUESTION F1: {results['eval_f1_question']:.4f}")
print("=" * 45)
```

### Reading Your Results

| Macro F1 | What it means |
|---|---|
| 0.00 | Model predicts all-O — increase COMMA/QUESTION weights |
| 0.40–0.55 | Baseline — model is learning but undertrained |
| 0.60–0.75 | Good — typical for xlm-roberta-large without extra data |
| 0.75–0.87 | Great — your extra data is helping |
| 0.87+ | Excellent — top leaderboard range |

If COMMA F1 is near 0 → raise its weight from 2.5 to 4.0 and retrain.  
If QUESTION F1 is near 0 → raise its weight from 5.0 to 7.0 and retrain.

---

## 10. Inference & Submission

```python
def predict(input_text: str) -> list[str]:
    """Return one label per whitespace-split word."""
    words = input_text.split()

    enc = tokenizer(
        words,
        is_split_into_words=True,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LEN,
    ).to(DEVICE)

    model.eval()
    with torch.no_grad():
        logits = model(**enc).logits      # (1, seq_len, 4)

    preds    = logits.argmax(-1)[0].cpu().numpy()
    word_ids = enc.word_ids(batch_index=0)

    result, seen = [], set()
    for idx, wid in enumerate(word_ids):
        if wid is not None and wid not in seen:
            result.append(ID2LABEL[preds[idx]])
            seen.add(wid)

    return result   # exactly len(words) labels


# ── Build submission ───────────────────────────────────────────────────────
predictions = []
for text in comp_test["input_text"]:
    labels = predict(text)
    predictions.append(" ".join(labels))

submission = pd.DataFrame({
    "id":     comp_test["id"],
    "labels": predictions,
})
submission.to_csv("submission.csv", index=False)
print(submission.head(10))
print(f"\nSubmission saved: {len(submission):,} rows")
```

---

## 11. Kaggle Notebook Structure

Split into **two notebooks** to avoid timeout:

### Notebook 1 — `data_pipeline.ipynb` (~1 hour)
```
Cell 1: Setup + imports
Cell 2: Download books + news + Wikipedia
Cell 3: auto-label all texts (process_text function)
Cell 4: Save extra_df to CSV  →  pd.to_csv("extra_data.csv")
```
After running: go to Output tab → you'll see `extra_data.csv`

### Notebook 2 — `train_and_submit.ipynb` (~1.5 hours)
```
Cell 1: Setup + imports
Cell 2: Load competition train.csv + extra_data.csv from Notebook 1
Cell 3: Combine and split
Cell 4: Build PunctuationDataset
Cell 5: Load KazNERD model
Cell 6: WeightedTrainer + compute_metrics
Cell 7: trainer.train()
Cell 8: trainer.evaluate()
Cell 9: predict() + save submission.csv
```
After running: click **"Submit to Competition"** → done.

---

## Full Data Flow — One Picture

```
HuggingFace Datasets                Competition Data
──────────────────                  ────────────────
kazakhBooks  (100k texts)           train.csv
kazakhNews   (100k texts)     +     (your actual labels)
kk-Wikipedia ( 50k texts)
        │
        │  split_into_sentences()
        │  sentence_to_pair()
        ▼
auto_labeled.csv
(~700k–1M rows, words + labels)
        │
        └──────────────┐
                       ▼
              combined training set
                       │
              PunctuationDataset
                       │
         KazNERD backbone (already knows Kazakh)
         + new 4-label classification head
                       │
              WeightedTrainer (5 epochs)
                       │
               best checkpoint
                       │
              predict on test.csv
                       │
              submission.csv  →  Kaggle Leaderboard
```

---

## Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| Macro F1 = 0.000 | Model only predicts O | Increase COMMA weight to 4.0, QUESTION to 7.0 |
| CUDA out of memory | Batch too large | Set `per_device_train_batch_size=8`, `gradient_accumulation_steps=2` |
| Loss is NaN | FP16 overflow | Set `fp16=False` or add `fp16_full_eval=False` |
| Val F1 much lower than train F1 | Overfitting | Reduce epochs to 3, increase `weight_decay` to 0.05 |
| Very slow data processing | Too many texts | Reduce N_BOOKS/N_NEWS to 50_000 each |
| Labels length != words length | Punctuation edge case | Safety guard in `PunctuationDataset` handles this |

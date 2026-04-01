# Further Fine-Tuning XLM-RoBERTa on Kazakh Text
### Domain-Adaptive Pre-Training (DAPT) → Then Punctuation Fine-Tuning

---

## The Big Idea — Why Do This?

XLM-RoBERTa already knows Kazakh — but only from general web crawls.  
Your competition text may be **news articles, books, formal sentences** with specific patterns.

The strategy is a **2-stage pipeline**:

```
Stage 1: DAPT (Domain-Adaptive Pre-Training)
  XLM-RoBERTa-large
       ↓
  Train on Kazakh literature/news with MLM
  (teach it Kazakh sentence structure, vocabulary, punctuation context)
       ↓
  Better Kazakh backbone

Stage 2: Fine-tuning (Punctuation Task)
  Better Kazakh backbone
       ↓
  Train on competition labeled data
  (O / COMMA / PERIOD / QUESTION)
       ↓
  Final model → submission
```

> Stage 1 has **no labels** — the model just reads Kazakh text and learns.  
> Stage 2 uses your **labeled competition data**.

---

## What is MLM? (Masked Language Modeling)

During Stage 1, you take normal Kazakh sentences and randomly **mask 15% of words**:

```
Original:  "Алматыда баспана қымбаттап жатыр"
Masked:    "Алматыда [MASK]   қымбаттап жатыр"
Task:      predict → "баспана"
```

The model learns Kazakh grammar and vocabulary patterns by trying to predict hidden words.  
No human labeling needed — the text itself is the supervision.

---

## Step 1 — Find Kazakh Datasets on HuggingFace

These are the best ready-to-use Kazakh datasets, ordered by usefulness:

### Dataset 1: `kz-transformers/multidomain-kazakh-dataset` ← Best choice
**24.8 million unique Kazakh texts** across 5 domains:

| Sub-dataset | Content | Size |
|---|---|---|
| `cc100-monolingual-crawled-data` | Web crawl Kazakh text | Large |
| `kazakhBooks` | Literature books | ✅ Most relevant |
| `leipzig` | General Kazakh sentences | Medium |
| `oscar` | Web text | Medium |
| `kazakhNews` | News articles | ✅ Very relevant |

```python
from datasets import load_dataset

# Load only the books subset (most relevant for your task)
books = load_dataset(
    "kz-transformers/multidomain-kazakh-dataset",
    "kazakhBooks",
    split="train"
)

# Load news subset
news = load_dataset(
    "kz-transformers/multidomain-kazakh-dataset",
    "kazakhNews",
    split="train"
)

print(books[0])
# {'text': 'Алматыда баспана қымбаттап жатыр...', 'id': '...'}
```

### Dataset 2: `wikimedia/wikipedia` (Kazakh Wikipedia)
Clean, formal Kazakh text — great for learning sentence structure.

```python
kaz_wiki = load_dataset(
    "wikimedia/wikipedia",
    "20231101.kk",   # kk = Kazakh language code
    split="train"
)
print(kaz_wiki[0]["text"][:200])
```

### Dataset 3: `Arailym-tleubayeva/small_kazakh_corpus`
A smaller corpus specifically built for MLM training on Kazakh. Good for quick experiments.

```python
small_corpus = load_dataset(
    "Arailym-tleubayeva/small_kazakh_corpus",
    split="train"
)
```

### Recommended Combination
Use **books + news + Wikipedia** together for maximum diversity:

```python
from datasets import concatenate_datasets

dapt_dataset = concatenate_datasets([books, news, kaz_wiki.select_columns(["text"])])
print(f"Total texts: {len(dapt_dataset):,}")
# Expected: ~25+ million texts
```

> On Kaggle free GPU, start with a **sample of 500k texts** — full dataset takes too long.

---

## Step 2 — Prepare Texts for MLM

MLM works on **raw text** — no labels, no word splitting.  
You just feed full sentences and let `DataCollatorForLanguageModeling` handle the masking automatically.

```python
from transformers import AutoTokenizer

MODEL_NAME = "FacebookAI/xlm-roberta-large"
MAX_LEN    = 256   # longer than punctuation task — full sentences

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def tokenize_for_mlm(examples):
    """Tokenize raw text. No label alignment needed — collator handles masking."""
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=MAX_LEN,
        padding=False,          # DataCollator will pad dynamically
        return_special_tokens_mask=True,  # needed for the collator
    )


# Apply tokenization
# Use a sample for Kaggle (full dataset is too large)
sample = dapt_dataset.shuffle(seed=42).select(range(500_000))

tokenized = sample.map(
    tokenize_for_mlm,
    batched=True,
    batch_size=1000,
    remove_columns=sample.column_names,  # remove 'text', 'id', etc.
    num_proc=2,
)

print(tokenized)
# Dataset with columns: input_ids, attention_mask, special_tokens_mask
```

---

## Step 3 — Set Up the MLM Data Collator

This is the key part of Stage 1. The `DataCollatorForLanguageModeling` automatically:
- Takes a batch of tokenized texts
- Randomly masks 15% of tokens with `[MASK]`
- Returns `labels` for only the masked positions (rest are `-100`, ignored by loss)

```python
from transformers import DataCollatorForLanguageModeling

mlm_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=True,                # True = masked LM (not causal LM)
    mlm_probability=0.15,    # mask 15% of tokens — standard from BERT paper
)
```

You don't write any masking code yourself — the collator does it on the fly during training.

---

## Step 4 — Load Model for MLM (NOT TokenClassification!)

For Stage 1, you need `AutoModelForMaskedLM` — this has the MLM head, not the token classification head.

```python
from transformers import AutoModelForMaskedLM

mlm_model = AutoModelForMaskedLM.from_pretrained(MODEL_NAME)
mlm_model.to(DEVICE)

print(f"Parameters: {sum(p.numel() for p in mlm_model.parameters())/1e6:.0f}M")
# ~560M — same backbone, different head
```

---

## Step 5 — Train Stage 1 (DAPT)

```python
from transformers import TrainingArguments, Trainer

# Split for validation
split = tokenized.train_test_split(test_size=0.01, seed=42)
mlm_train = split["train"]
mlm_val   = split["test"]

mlm_args = TrainingArguments(
    output_dir                  = "./xlmr_kazakh_dapt",
    num_train_epochs            = 3,          # 1-3 epochs is usually enough for DAPT
    per_device_train_batch_size = 8,
    per_device_eval_batch_size  = 16,
    gradient_accumulation_steps = 4,          # effective batch = 32
    learning_rate               = 1e-4,       # higher LR than fine-tuning — DAPT standard
    weight_decay                = 0.01,
    warmup_ratio                = 0.05,
    lr_scheduler_type           = "cosine",
    evaluation_strategy         = "steps",
    eval_steps                  = 500,
    save_strategy               = "steps",
    save_steps                  = 500,
    load_best_model_at_end      = True,
    metric_for_best_model       = "eval_loss",   # lower is better for MLM
    greater_is_better           = False,
    fp16                        = True,
    logging_steps               = 100,
    report_to                   = "none",
    seed                        = 42,
)

mlm_trainer = Trainer(
    model         = mlm_model,
    args          = mlm_args,
    train_dataset = mlm_train,
    eval_dataset  = mlm_val,
    data_collator = mlm_collator,   # handles masking automatically
    tokenizer     = tokenizer,
)

mlm_trainer.train()

# Save the adapted backbone
mlm_trainer.save_model("./xlmr_kazakh_dapt/final")
print("Stage 1 complete — Kazakh-adapted backbone saved.")
```

> **Kaggle tip:** 3 epochs on 500k texts takes ~3-4 hours on T4. Run overnight or reduce to 1 epoch.

---

## Step 6 — Stage 2: Load Adapted Model for Punctuation

Now you take the backbone you just trained and attach a **token classification head** to it.  
This is a single line change — you load from your saved path instead of the Hub:

```python
from transformers import AutoModelForTokenClassification

LABEL_LIST = ["O", "COMMA", "PERIOD", "QUESTION"]
LABEL2ID   = {l: i for i, l in enumerate(LABEL_LIST)}
ID2LABEL   = {i: l for i, l in enumerate(LABEL_LIST)}

# ← Key change: load from your DAPT checkpoint, not from Hub
punct_model = AutoModelForTokenClassification.from_pretrained(
    "./xlmr_kazakh_dapt/final",   # your Kazakh-adapted backbone
    num_labels=4,
    id2label=ID2LABEL,
    label2id=LABEL2ID,
    ignore_mismatched_sizes=True,   # replaces MLM head with classification head
)
punct_model.to(DEVICE)
```

Everything else — dataset, tokenization, training loop, submission — stays **exactly the same** as in the original guide. The only difference is what you loaded the weights from.

---

## Step 7 — Fine-Tune on Punctuation Task (Stage 2)

Use the same code from the original guide with the new model:

```python
# Same WeightedTrainer, same compute_metrics, same TrainingArguments
# Just use punct_model instead of the original model

punct_args = TrainingArguments(
    output_dir              = "./xlmr_punct_v2",
    num_train_epochs        = 5,
    per_device_train_batch_size = 16,
    per_device_eval_batch_size  = 32,
    learning_rate           = 2e-5,     # lower LR for fine-tuning
    weight_decay            = 0.01,
    warmup_ratio            = 0.1,
    lr_scheduler_type       = "cosine",
    evaluation_strategy     = "epoch",
    save_strategy           = "epoch",
    load_best_model_at_end  = True,
    metric_for_best_model   = "macro_f1",
    greater_is_better       = True,
    fp16                    = True,
    logging_steps           = 100,
    report_to               = "none",
    seed                    = 42,
)

trainer_v2 = WeightedTrainer(      # same WeightedTrainer from original guide
    model           = punct_model,  # ← Kazakh-adapted model
    args            = punct_args,
    train_dataset   = train_dataset,
    eval_dataset    = val_dataset,
    tokenizer       = tokenizer,
    data_collator   = DataCollatorForTokenClassification(tokenizer),
    compute_metrics = compute_metrics,
)

trainer_v2.train()
```

---

## Full Pipeline Summary

```
HuggingFace Hub
    │
    ▼
FacebookAI/xlm-roberta-large   (general multilingual weights)
    │
    │  Stage 1: Domain-Adaptive Pre-Training (DAPT)
    │  Dataset: kz-transformers/multidomain-kazakh-dataset
    │           (kazakhBooks + kazakhNews + Kazakh Wikipedia)
    │  Task:    Masked Language Modeling (predict [MASK] tokens)
    │  Epochs:  1–3
    │  LR:      1e-4
    ▼
xlmr_kazakh_dapt/final         (Kazakh-adapted backbone)
    │
    │  Stage 2: Punctuation Fine-Tuning
    │  Dataset: competition train.csv
    │  Task:    Token Classification (O/COMMA/PERIOD/QUESTION)
    │  Epochs:  5
    │  LR:      2e-5
    ▼
xlmr_punct_v2/                 (final model)
    │
    ▼
submission.csv                 (Kaggle submission)
```

---

## Kaggle Notebook Structure

Run these as **separate notebooks** to avoid timeout:

| Notebook | What it does | Runtime |
|---|---|---|
| `1_dapt.ipynb` | Stage 1 — MLM on Kazakh text | ~3–4 hrs |
| `2_punctuation.ipynb` | Stage 2 — Punctuation fine-tuning | ~45 min |
| `3_inference.ipynb` | Generate submission.csv | ~5 min |

In Notebook 2, load the saved model from Notebook 1 via Kaggle's "Add Data" → "Your Work" → select the output of Notebook 1.

---

## Expected Improvement

| Model | Expected Macro F1 |
|---|---|
| xlm-roberta-large (no DAPT) | 0.70 – 0.78 |
| xlm-roberta-large + DAPT on Kazakh text | **0.78 – 0.87** |
| + Ensemble with base model | 0.82 – 0.89 |

DAPT helps most on **COMMA** — the hardest class — because commas depend heavily on Kazakh syntax patterns that the model learns during Stage 1.

---

## Quick Reference: Key Differences Between Stage 1 and Stage 2

| | Stage 1 (DAPT) | Stage 2 (Fine-tuning) |
|---|---|---|
| Model class | `AutoModelForMaskedLM` | `AutoModelForTokenClassification` |
| Data | Raw Kazakh text (no labels) | Labeled competition data |
| Collator | `DataCollatorForLanguageModeling(mlm=True)` | `DataCollatorForTokenClassification` |
| Loss | MLM cross-entropy (built-in) | Weighted cross-entropy (custom) |
| Learning rate | `1e-4` (higher) | `2e-5` (lower) |
| Metric to watch | `eval_loss` (lower = better) | `macro_f1` (higher = better) |
| Epochs | 1–3 | 3–5 |
| Purpose | Teach Kazakh language | Teach punctuation task |

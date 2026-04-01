# Kazakh Punctuation Restoration — How It Works

## What This Does

Takes unpunctuated Kazakh text and predicts where commas, periods, and question marks should go.

**Was** (raw input from speech-to-text):
```
сәлем менің атым бақыт қалың қалай
```

**Became** (after model prediction):
```
Сәлем, менің атым бақыт. Қалың қалай?
```

---

## The Labels

Each word gets exactly one label:

| Word   | Label    | What it means                |
|--------|----------|------------------------------|
| сәлем  | COMMA    | put `,` after this word      |
| менің  | O        | no punctuation (most words)  |
| атым   | O        | no punctuation               |
| бақыт  | PERIOD   | put `.` after this word      |
| қалың  | O        | no punctuation               |
| қалай  | QUESTION | put `?` after this word      |

~85% of words are `O` — that's normal. The model's real challenge is catching the rare COMMA/PERIOD/QUESTION cases.

---

## Two-Stage Pipeline

```
Stage 1: DAPT (teach model Kazakh language)
   XLM-RoBERTa-large (generic multilingual)
        ↓ reads 500k Kazakh texts (books, news, wiki)
        ↓ learns to predict [MASK]ed words
   Kazakh-adapted backbone (saved to ./xlmr_kazakh_dapt/final)

Stage 2: Fine-tune (teach model punctuation)
   Kazakh-adapted backbone
        ↓ trains on labeled competition data
        ↓ learns O/COMMA/PERIOD/QUESTION per word
   Final model → submission.csv
```

### Why Stage 1 helps

XLM-RoBERTa already knows some Kazakh from general web crawls, but it's shallow. Stage 1 reads hundreds of thousands of real Kazakh sentences — books, news, Wikipedia — so it deeply learns Kazakh grammar patterns. This helps Stage 2 because comma and period placement depends on sentence structure.

**Expected improvement**: Macro F1 goes from ~0.74 (no DAPT) to ~0.83 (with DAPT).

---

## How It Works Under The Hood

### strip_and_label() — extracting training data

Takes real Kazakh text and creates training pairs automatically:

```
Was:    "Алматыда баспана қымбаттап жатыр, бірақ сатылып жатыр."
Became: clean  = "алматыда баспана қымбаттап жатыр бірақ сатылып жатыр"
        labels = "O        O       O          COMMA O     O       PERIOD"
```

Handles edge cases: `«quotes»` get stripped, `12.5` stays as a number (not period), `...` becomes PERIOD, `!` maps to PERIOD, `;` and `:` map to COMMA.

### Subword alignment — the tricky part

XLM-RoBERTa splits words into subword pieces:

```
Word:       ["сәлем",   "менің"]
Subwords:   ["▁сәлем",  "▁мен",  "ің"]
Labels:     [ COMMA,      O,     -100 ]
```

Only the FIRST subword gets the real label. Continuations get -100 (ignored by the loss function). This way the model sees a label for every word even though it works on subwords.

### Weighted loss — handling class imbalance

O is ~85% of all labels. Without weighting the model just predicts O for everything (which scores 0.000 on the competition metric since O is excluded).

```
Weights: [O=0.05, COMMA=2.5, PERIOD=1.5, QUESTION=4.0]
```

QUESTION gets 80x more weight than O because it's the rarest class (~1%).

---

## File Structure

```
src/
├── config.py          constants and hyperparameters
├── dapt_config.py     DAPT-specific settings
├── dapt_data.py       load Kazakh datasets from HuggingFace for MLM
├── dapt_train.py      Stage 1 — masked language model training
├── data_utils.py      strip_and_label() and CSV loading
├── dataset.py         tokenization + PyTorch datasets
├── model.py           model factory + WeightedTrainer
├── train.py           Stage 2 — punctuation fine-tuning
├── predict.py         inference + submission generation
├── evaluate.py        Macro F1 scoring + text reconstruction
└── visualize.py       word-by-word prediction viewer

tests/
├── test_dapt_data.py  data filtering + MLM tokenization tests
├── test_data_utils.py strip_and_label edge cases
├── test_dataset.py    subword alignment tests
├── test_evaluate.py   F1 scoring tests
├── test_predict.py    submission format tests
└── test_visualize.py  visualization output tests
```

---

## How to Run

### 1. Run tests (no GPU needed)
```bash
python -m pytest tests/ -v
```

### 2. Quick demo
```bash
python main.py
```

### 3. Stage 1 — DAPT (Kaggle GPU, ~3-4 hours)
```bash
python -m src.dapt_train --sample_size 500000 --epochs 3 --output_dir ./xlmr_kazakh_dapt
```

Pick specific datasets if you want:
```bash
python -m src.dapt_train --datasets books news --sample_size 200000
```

### 4. Stage 2 — Punctuation fine-tuning (~45 min)

Without DAPT (baseline):
```bash
python -m src.train --train_csv data/train.csv --output_dir ./xlmr_punct
```

With DAPT (better results):
```bash
python -m src.train --train_csv data/train.csv --model_name ./xlmr_kazakh_dapt/final --output_dir ./xlmr_punct_v2
```

### 5. Generate submission
```bash
python -m src.predict --model_dir ./xlmr_punct_v2/best --test_csv data/test.csv
```

### 6. See results clearly
```bash
# single text
python -m src.visualize --model_dir ./xlmr_punct_v2/best \
    --text "сәлем менің атым бақыт қалың қалай"

# from CSV + save to file
python -m src.visualize --model_dir ./xlmr_punct_v2/best \
    --input_file data/sample_test.csv --output results.txt
```

Output looks like:
```
INPUT:  сәлем менің атым бақыт қалың қалай

WORD-BY-WORD PREDICTIONS:
  Word     │ Label    │ Confidence
  ─────────┼──────────┼───────────
  сәлем    │ COMMA    │ 0.94
  менің    │ O        │ 0.98
  атым     │ O        │ 0.97
  бақыт    │ PERIOD   │ 0.91
  қалың    │ O        │ 0.96
  қалай    │ QUESTION │ 0.89

LABELS: COMMA O O PERIOD O QUESTION
RESULT: Сәлем, менің атым бақыт. Қалың қалай?
```

This shows exactly: the starting text → what label each word got → the final result.

---

## Kaggle Notebook Setup

Run as separate notebooks to avoid GPU timeout:

| Notebook | What to run | Time |
|----------|-------------|------|
| 1_dapt.ipynb | `python -m src.dapt_train` | ~3-4 hrs |
| 2_punctuation.ipynb | `python -m src.train --model_name <dapt_path>` | ~45 min |
| 3_inference.ipynb | `python -m src.predict` + `python -m src.visualize` | ~5 min |

In Notebook 2, add Notebook 1's output as data via "Add Data" → "Your Work".

---

## Common Issues

| Problem | Fix |
|---------|-----|
| Model predicts all-O, score is 0.0 | Increase class weights for COMMA/QUESTION |
| OOM on Kaggle GPU | Reduce batch size to 8, use gradient accumulation |
| Low QUESTION recall | Increase QUESTION weight to 5.0-6.0 |
| NaN loss with fp16 | Try bf16=True or disable fp16 |
| Truncation drops end of sentences | Increase MAX_LEN to 256 |

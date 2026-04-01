# Kazakh Punctuation Restoration

## What This Does

Takes unpunctuated Kazakh text and predicts where commas, periods, and question marks go.

**Was** (from speech-to-text):
```
сәлем менің атым бақыт қалың қалай
```

**Became** (after model prediction):
```
Сәлем, менің атым бақыт. Қалың қалай?
```

---

## How It Works

### The Model — KazNERD

We use `xlm-roberta-large-kaznerd` — a 560M parameter model already fine-tuned on Kazakh named entity recognition. It deeply understands Kazakh sentence structure, so we just replace its NER head with a 4-label punctuation head.

### Auto-Labeling — How We Get Training Data

Any Kazakh text with punctuation can become training data:

```
Was:    "Алматы үлкен қала, солтүстікте емес."
Became: words  = ["алматы", "үлкен", "қала", "солтүстікте", "емес"]
        labels = ["O",      "O",     "COMMA", "O",           "PERIOD"]
```

We download books + news + Wikipedia from HuggingFace, split into sentences, and auto-generate hundreds of thousands of labeled rows.

### Weighted Loss — Handling Imbalance

| Label    | Frequency | Weight |
|----------|-----------|--------|
| O        | ~85%      | 0.05   |
| PERIOD   | ~10%      | 1.5    |
| COMMA    | ~4%       | 2.5    |
| QUESTION | ~1%       | 5.0    |

Without weighting → model predicts all O → score 0.0.

---

## File Structure

```
src/
├── config.py        constants (KazNERD model, labels, weights)
├── data_utils.py    auto-labeling from raw text + HF data download
├── dataset.py       tokenization + PyTorch dataset
├── model.py         model factory + WeightedTrainer
├── train.py         training pipeline (comp data + optional HF data)
├── predict.py       inference + submission generation
├── evaluate.py      Macro F1 scoring + text reconstruction
└── visualize.py     word-by-word results viewer
```

---

## How to Run

### Quick test (~5 min on GPU, uses only 500 competition rows)
```bash
python -m src.train
```

### With HuggingFace data (~30 min on GPU)
```bash
python -m src.train --use_hf_data --n_books 10000 --n_news 10000 --n_wiki 5000
```

### Generate submission
```bash
python -m src.predict --model_dir ./kaznerd_punct/best
```

### See results word by word
```bash
python -m src.visualize --model_dir ./kaznerd_punct/best \
    --text "сәлем менің атым бақыт қалың қалай"
```

Output:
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

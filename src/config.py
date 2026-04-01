"""config.py — all constants in one place."""

import torch

# labels
LABEL_LIST = ["O", "COMMA", "PERIOD", "QUESTION"]
LABEL2ID   = {l: i for i, l in enumerate(LABEL_LIST)}
ID2LABEL   = {i: l for i, l in enumerate(LABEL_LIST)}
NUM_LABELS = len(LABEL_LIST)
SCORED_LABELS = ["COMMA", "PERIOD", "QUESTION"]

# model — KazNERD already understands Kazakh deeply
MODEL_NAME = "yeshpanovrustem/xlm-roberta-large-kaznerd"

# tokenization
MAX_LEN = 128

# training
BATCH_SIZE_TRAIN = 16
BATCH_SIZE_EVAL  = 32
NUM_EPOCHS       = 5
LEARNING_RATE    = 2e-5
WEIGHT_DECAY     = 0.01
WARMUP_RATIO     = 0.1
SEED             = 42

# class weights — O is ~85% so down-weight it, QUESTION is ~1% so up-weight a lot
CLASS_WEIGHTS = [0.05, 2.5, 1.5, 5.0]  # [O, COMMA, PERIOD, QUESTION]

# competition data paths
COMP_TRAIN_CSV = "kaz-punct-hackathon/train_example.csv"
COMP_TEST_CSV  = "kaz-punct-hackathon/test.csv"

# HF dataset sampling defaults (keep training ~30 min)
HF_N_BOOKS = 10_000
HF_N_NEWS  = 10_000
HF_N_WIKI  = 5_000

# what punctuation maps to which label
PUNCT_TO_LABEL = {
    ",": "COMMA",
    ".": "PERIOD",
    "!": "PERIOD",
    "?": "QUESTION",
    ";": "COMMA",
    ":": "COMMA",
}

STRIP_CHARS = "«»\"''\"\"()[]{}—–"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

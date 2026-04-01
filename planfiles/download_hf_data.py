"""
Run this locally to download Kazakh HuggingFace data and save as CSVs.
Then upload the two CSVs to Kaggle as a dataset named 'kaz-hf-data'.

Usage:
    cd /Users/nazirasabyraly/Desktop/wish
    .venv/bin/python planfiles/download_hf_data.py
"""

import os
import time
import pandas as pd
from datasets import load_dataset

SEED         = 42
N_MULTI_SAVE = 60_000   # texts from multidomain dataset
N_WIKI_SAVE  = 30_000   # articles from Kazakh Wikipedia
OUT_DIR      = os.path.join(os.path.dirname(__file__), "hf_data")

os.makedirs(OUT_DIR, exist_ok=True)

# ── 1. Multidomain Kazakh dataset ─────────────────────────────────────
print("=" * 60)
print(f"Downloading kz-transformers/multidomain-kazakh-dataset ...")
print(f"  Saving {N_MULTI_SAVE:,} texts → {OUT_DIR}/multidomain_kaz.csv")
t0 = time.time()

multi = load_dataset("kz-transformers/multidomain-kazakh-dataset", split="train")
print(f"  Full dataset: {len(multi):,} texts")

text_col = "text" if "text" in multi.column_names else multi.column_names[0]
print(f"  Text column: '{text_col}'")

n = min(N_MULTI_SAVE, len(multi))
sample = multi.shuffle(seed=SEED).select(range(n))
df = pd.DataFrame({"text": [row[text_col] for row in sample]}).dropna()
df.to_csv(f"{OUT_DIR}/multidomain_kaz.csv", index=False)

size_mb = os.path.getsize(f"{OUT_DIR}/multidomain_kaz.csv") / 1024 / 1024
print(f"  Saved: {len(df):,} rows  |  {size_mb:.1f} MB  |  {time.time()-t0:.0f}s")

# ── 2. Kazakh Wikipedia ───────────────────────────────────────────────
print()
print(f"Downloading wikimedia/wikipedia (Kazakh, 20231101.kk) ...")
print(f"  Saving {N_WIKI_SAVE:,} articles → {OUT_DIR}/wiki_kaz.csv")
t0 = time.time()

wiki = load_dataset("wikimedia/wikipedia", "20231101.kk", split="train")
print(f"  Full dataset: {len(wiki):,} articles")

n = min(N_WIKI_SAVE, len(wiki))
sample = wiki.shuffle(seed=SEED).select(range(n))
df = pd.DataFrame({"text": [row["text"] for row in sample]}).dropna()
df.to_csv(f"{OUT_DIR}/wiki_kaz.csv", index=False)

size_mb = os.path.getsize(f"{OUT_DIR}/wiki_kaz.csv") / 1024 / 1024
print(f"  Saved: {len(df):,} rows  |  {size_mb:.1f} MB  |  {time.time()-t0:.0f}s")

# ── 3. Summary ────────────────────────────────────────────────────────
print()
print("=" * 60)
print("  DONE — files saved to:")
for fname in ["multidomain_kaz.csv", "wiki_kaz.csv"]:
    path = f"{OUT_DIR}/{fname}"
    size_mb = os.path.getsize(path) / 1024 / 1024
    rows = len(pd.read_csv(path))
    print(f"    {path}")
    print(f"      {rows:,} rows  |  {size_mb:.1f} MB")
print()
print("Next: upload both CSVs to Kaggle as a dataset named 'kaz-hf-data'")
print("  Option A (browser): kaggle.com/datasets/new  → drag & drop both files")
print("  Option B (CLI):     kaggle datasets create -p planfiles/hf_data --dir-mode zip")
print("=" * 60)

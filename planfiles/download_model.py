"""
Download xlm-roberta-large-kaznerd locally, then upload to Kaggle as a dataset.
Uses no GPU; run in a venv with internet.

  # Create venv (once)
  python -m venv .venv
  .venv\\Scripts\\activate   # Windows
  # .venv/bin/activate      # macOS/Linux

  # Install deps
  pip install -r planfiles/requirements_model.txt

  # Run (from repo root)
  python planfiles/download_model.py

Then zip planfiles/model_data/kaznerd/ (so config.json is at zip root) and upload
to kaggle.com/datasets/new as dataset 'kaz-kaznerd-model'. Add it to the
competition notebook via Add Data → Your Datasets.
"""

import os
from transformers import AutoTokenizer, AutoModelForTokenClassification

MODEL_NAME = "yeshpanovrustem/xlm-roberta-large-kaznerd"
OUT_DIR    = os.path.join(os.path.dirname(__file__), "model_data", "kaznerd")

os.makedirs(OUT_DIR, exist_ok=True)

print(f"Downloading tokenizer from {MODEL_NAME} ...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.save_pretrained(OUT_DIR)
print(f"  Tokenizer saved to {OUT_DIR}")

print(f"Downloading model weights (~2 GB, will take a few minutes) ...")
model = AutoModelForTokenClassification.from_pretrained(MODEL_NAME)
model.save_pretrained(OUT_DIR)
print(f"  Model saved to {OUT_DIR}")

# Show what was saved
total_mb = sum(
    os.path.getsize(os.path.join(root, f))
    for root, _, files in os.walk(OUT_DIR)
    for f in files
) / 1024 / 1024

print(f"\nTotal size: {total_mb:.0f} MB")
print(f"Files saved to: {OUT_DIR}")
print()
print("Upload to Kaggle:")
print("  1. Zip the folder above (kaznerd) so config.json is at the zip root.")
print("  2. Go to kaggle.com/datasets/new → New Dataset")
print("  3. Upload the zip, name it: kaz-kaznerd-model")
print("  4. In the competition notebook: Add Data → Your Datasets → kaz-kaznerd-model")

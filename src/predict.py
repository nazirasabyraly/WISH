"""predict.py — inference on test set + submission generation.

Usage:
    python -m src.predict --model_dir ./kaznerd_punct/best
    python -m src.predict --model_dir ./kaznerd_punct/best --test_csv kaz-punct-hackathon/test.csv
"""

from __future__ import annotations

import argparse

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification

from .config import ID2LABEL, LABEL_LIST, MAX_LEN, COMP_TEST_CSV


def predict_row(input_text, model, tokenizer, max_len=MAX_LEN, device=None):
    """Predict one label per word."""
    if device is None:
        device = next(model.parameters()).device

    words = input_text.split()
    enc = tokenizer(
        words,
        is_split_into_words=True,
        return_tensors="pt",
        truncation=True,
        max_length=max_len,
    ).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(**enc).logits

    preds = logits.argmax(-1)[0].cpu().numpy()
    word_ids = enc.word_ids(batch_index=0)

    result, seen = [], set()
    for idx, wid in enumerate(word_ids):
        if wid is not None and wid not in seen:
            result.append(ID2LABEL[preds[idx]])
            seen.add(wid)

    # pad if truncation cut some words
    while len(result) < len(words):
        result.append("O")

    return result


def generate_submission(test_df, model, tokenizer, output_path="submission.csv", max_len=MAX_LEN):
    """Generate Kaggle submission CSV."""
    predictions = []
    for _, row in test_df.iterrows():
        labels = predict_row(row["input_text"], model, tokenizer, max_len)
        predictions.append(" ".join(labels))

    submission = pd.DataFrame({"id": test_df["id"], "labels": predictions})

    # validate
    errors = validate_submission(test_df, submission)
    if errors:
        print(f"⚠️  Warnings ({len(errors)} rows):")
        for err in errors[:5]:
            print(f"    {err}")

    submission.to_csv(output_path, index=False)
    print(f"Submission saved to {output_path} ({len(submission)} rows)")
    return submission


def validate_submission(test_df, submission_df):
    """Check submission format."""
    errors = []
    if len(test_df) != len(submission_df):
        errors.append(f"Row count mismatch: test={len(test_df)}, submission={len(submission_df)}")

    valid_labels = set(LABEL_LIST)
    for _, (test_row, sub_row) in enumerate(
        zip(test_df.itertuples(), submission_df.itertuples())
    ):
        expected = len(test_row.input_text.split())
        pred_labels = sub_row.labels.split()
        if expected != len(pred_labels):
            errors.append(f"{test_row.id}: expected {expected} labels, got {len(pred_labels)}")
        invalid = [l for l in pred_labels if l not in valid_labels]
        if invalid:
            errors.append(f"{test_row.id}: invalid labels {invalid[:3]}")

    return errors


def main():
    parser = argparse.ArgumentParser(description="Generate submission CSV")
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--test_csv", default=COMP_TEST_CSV)
    parser.add_argument("--output", default="submission.csv")
    parser.add_argument("--max_len", type=int, default=MAX_LEN)
    args = parser.parse_args()

    print(f"Device: {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForTokenClassification.from_pretrained(args.model_dir)
    model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    test_df = pd.read_csv(args.test_csv)
    generate_submission(test_df, model, tokenizer, args.output, args.max_len)


if __name__ == "__main__":
    main()

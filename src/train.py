"""train.py — full training pipeline.

Usage:
    # just competition data (fast, ~5 min with GPU)
    python -m src.train

    # with HuggingFace auto-labeled data (~30 min with GPU)
    python -m src.train --use_hf_data --n_books 10000 --n_news 10000 --n_wiki 5000
"""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
import torch
import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, DataCollatorForTokenClassification

from .config import (
    MODEL_NAME, MAX_LEN, SEED, DEVICE,
    COMP_TRAIN_CSV, HF_N_BOOKS, HF_N_NEWS, HF_N_WIKI,
)
from .dataset import PunctuationDataset
from .model import create_model, WeightedTrainer, get_training_args
from .evaluate import compute_metrics_for_trainer


def main():
    parser = argparse.ArgumentParser(description="Train punctuation model")
    parser.add_argument("--train_csv", default=COMP_TRAIN_CSV)
    parser.add_argument("--output_dir", default="./kaznerd_punct")
    parser.add_argument("--test_size", type=float, default=0.1)
    parser.add_argument("--max_len", type=int, default=MAX_LEN)
    parser.add_argument("--model_name", default=MODEL_NAME)

    # HF data options
    parser.add_argument("--use_hf_data", action="store_true",
                        help="Download and auto-label HuggingFace Kazakh text")
    parser.add_argument("--n_texts", type=int, default=HF_N_BOOKS + HF_N_NEWS,
                        help="Number of texts from multidomain dataset")
    parser.add_argument("--n_wiki", type=int, default=HF_N_WIKI,
                        help="Number of Wikipedia articles")

    args = parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print(f"Device: {DEVICE}")

    # load competition data
    comp_df = pd.read_csv(args.train_csv)
    print(f"Competition data: {len(comp_df):,} rows")

    # split competition data — validate ONLY on competition data
    comp_train, comp_val = train_test_split(
        comp_df, test_size=args.test_size, random_state=SEED,
    )
    comp_train = comp_train.reset_index(drop=True)
    comp_val = comp_val.reset_index(drop=True)

    # optionally add HF auto-labeled data
    if args.use_hf_data:
        from .data_utils import generate_hf_data
        extra_df = generate_hf_data(args.n_texts, args.n_wiki)

        # combine: competition train + auto-labeled
        final_train = pd.concat([comp_train, extra_df], ignore_index=True)
        final_train = final_train.sample(frac=1, random_state=SEED).reset_index(drop=True)

        # show label distribution
        all_labels = []
        for row in extra_df["labels"]:
            all_labels.extend(row.split())
        counter = Counter(all_labels)
        total = sum(counter.values())
        print("\nAuto-labeled distribution:")
        for label, count in counter.most_common():
            print(f"  {label:10s} {count:8,} ({100*count/total:.1f}%)")
    else:
        final_train = comp_train

    print(f"\nFinal train: {len(final_train):,} | Val: {len(comp_val):,}")

    # tokenizer + datasets
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    train_dataset = PunctuationDataset(final_train, tokenizer, args.max_len)
    val_dataset = PunctuationDataset(comp_val, tokenizer, args.max_len)

    # model
    model = create_model(args.model_name)
    model.to(DEVICE)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {total_params / 1e6:.0f}M parameters")

    # trainer
    training_args = get_training_args(args.output_dir)
    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer, pad_to_multiple_of=8),
        compute_metrics=compute_metrics_for_trainer,
    )

    print("Starting training...")
    trainer.train()

    results = trainer.evaluate()
    print(f"\nResults:")
    print(f"  Macro F1:    {results['eval_macro_f1']:.4f}")
    print(f"  COMMA F1:    {results['eval_f1_comma']:.4f}")
    print(f"  PERIOD F1:   {results['eval_f1_period']:.4f}")
    print(f"  QUESTION F1: {results['eval_f1_question']:.4f}")

    best_dir = f"{args.output_dir}/best"
    trainer.save_model(best_dir)
    tokenizer.save_pretrained(best_dir)
    print(f"Model saved to {best_dir}")


if __name__ == "__main__":
    main()

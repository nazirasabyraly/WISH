"""main.py — quick demo of the pipeline using competition data.

Run: python main.py
"""

from src.data_utils import strip_and_label, process_text, validate_alignment
from src.evaluate import compute_macro_f1, per_class_f1, render_predictions
from src.config import LABEL_LIST, SCORED_LABELS, COMP_TRAIN_CSV, COMP_TEST_CSV


def main():
    print("=" * 60)
    print("  KAZAKH PUNCTUATION RESTORATION — DEMO")
    print("=" * 60)

    # 1. auto-labeling demo
    print("\n📝 AUTO-LABELING (how we generate training data)")
    print("-" * 50)

    raw_texts = [
        "Сәлем, менің атым Бақыт. Қалың қалай?",
        "Алматы үлкен қала, солтүстікте емес.",
        "Бүгін ауа райы жақсы!",
    ]

    for raw in raw_texts:
        clean, labels = strip_and_label(raw)
        print(f"\n  Was:    {raw}")
        print(f"  Clean:  {clean}")
        print(f"  Labels: {labels}")

    # 2. sentence splitting demo
    print("\n\n📄 SENTENCE SPLITTING (how paragraphs become rows)")
    print("-" * 50)

    paragraph = "Алматы үлкен қала. Онда көп адам тұрады, жақсы. Ал сіз?"
    rows = process_text(paragraph)
    print(f"\n  Input paragraph: {paragraph}")
    for i, row in enumerate(rows):
        print(f"  Row {i+1}: {row['input_text']}")
        print(f"         {row['labels']}")

    # 3. scoring demo
    print("\n\n📊 MACRO F1 SCORING")
    print("-" * 50)

    y_true = ["COMMA", "O", "O", "PERIOD", "O", "QUESTION"]
    y_pred_good = ["COMMA", "O", "O", "PERIOD", "O", "QUESTION"]
    y_pred_bad = ["O", "O", "O", "O", "O", "O"]

    print(f"\n  Perfect: {compute_macro_f1(y_true, y_pred_good):.4f}")
    print(f"  All-O:   {compute_macro_f1(y_true, y_pred_bad):.4f} (this is why weighted loss matters)")

    # 4. competition data
    print("\n\n📦 COMPETITION DATA")
    print("-" * 50)

    try:
        import pandas as pd
        train_df = pd.read_csv(COMP_TRAIN_CSV)
        test_df = pd.read_csv(COMP_TEST_CSV)
        print(f"\n  Train: {len(train_df)} rows")
        print(f"  Test:  {len(test_df)} rows")

        print("\n  First 3 training examples:")
        for _, row in train_df.head(3).iterrows():
            rendered = render_predictions(row["input_text"], row["labels"])
            print(f"    {row['id']}: {rendered}")
    except FileNotFoundError as e:
        print(f"\n  ⚠️  {e}")

    # 5. how to run
    print("\n\n" + "=" * 60)
    print("  HOW TO RUN")
    print("=" * 60)
    print("""
  # train with just competition data (~5 min on GPU)
  python -m src.train

  # train with HuggingFace data (~30 min on GPU)
  python -m src.train --use_hf_data

  # generate submission
  python -m src.predict --model_dir ./kaznerd_punct/best

  # see results word by word
  python -m src.visualize --model_dir ./kaznerd_punct/best --text "сәлем менің атым бақыт"
""")


if __name__ == "__main__":
    main()
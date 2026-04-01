"""visualize.py — see exactly how the model assigns punctuation labels.

Usage:
    python -m src.visualize --model_dir ./xlmr_punct_v2/best --text "сәлем менің атым бақыт"
    python -m src.visualize --model_dir ./xlmr_punct_v2/best --input_file data/sample_test.csv --output results.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
import pandas as pd
from transformers import AutoTokenizer, AutoModelForTokenClassification

from .config import ID2LABEL, MAX_LEN
from .evaluate import render_predictions


def predict_with_confidence(
    input_text: str,
    model: AutoModelForTokenClassification,
    tokenizer: AutoTokenizer,
    max_len: int = MAX_LEN,
    device: torch.device | None = None,
) -> list[dict]:
    """Predict labels + softmax confidence for each word."""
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
        logits = model(**enc).logits[0]

    probs = F.softmax(logits, dim=-1).cpu()
    preds = logits.argmax(-1).cpu().numpy()
    word_ids = enc.word_ids(batch_index=0)

    results: list[dict] = []
    seen: set[int] = set()

    for idx, wid in enumerate(word_ids):
        if wid is not None and wid not in seen:
            label_id = preds[idx]
            results.append({
                "word": words[wid],
                "label": ID2LABEL[label_id],
                "confidence": float(probs[idx, label_id]),
            })
            seen.add(wid)

    while len(results) < len(words):
        results.append({"word": words[len(results)], "label": "O", "confidence": 0.0})

    return results


def format_word_table(predictions: list[dict]) -> str:
    """Build an aligned word-by-word table."""
    if not predictions:
        return "  (no predictions)"

    max_word = max(len(p["word"]) for p in predictions)
    max_word = max(max_word, 4)

    lines = []
    lines.append(f"  {'Word':<{max_word}} │ {'Label':<8} │ Confidence")
    lines.append(f"  {'─' * max_word}─┼──────────┼───────────")
    for p in predictions:
        lines.append(f"  {p['word']:<{max_word}} │ {p['label']:<8} │ {p['confidence']:.2f}")
    return "\n".join(lines)


def format_single_result(input_text: str, predictions: list[dict]) -> str:
    """Full visualization for one text sample."""
    labels_str = " ".join(p["label"] for p in predictions)
    rendered = render_predictions(input_text, labels_str)

    parts = []
    parts.append(f"INPUT:  {input_text}")
    parts.append("")
    parts.append("WORD-BY-WORD PREDICTIONS:")
    parts.append(format_word_table(predictions))
    parts.append("")
    parts.append(f"LABELS: {labels_str}")
    parts.append(f"RESULT: {rendered}")
    return "\n".join(parts)


def save_report(texts, model, tokenizer, output_path, max_len=MAX_LEN):
    """Run predictions on multiple texts and save to file."""
    device = next(model.parameters()).device
    blocks = []

    for i, text in enumerate(texts, 1):
        preds = predict_with_confidence(text, model, tokenizer, max_len, device)
        block = format_single_result(text, preds)
        blocks.append(f"{'=' * 60}\n  Sample {i}\n{'=' * 60}\n{block}")

    report = "\n\n".join(blocks) + "\n"
    Path(output_path).write_text(report, encoding="utf-8")
    print(f"Report saved to {output_path} ({len(texts)} samples)")
    return report


def main():
    parser = argparse.ArgumentParser(description="Visualize punctuation predictions word by word")
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--text", help="Single text to predict on")
    parser.add_argument("--input_file", help="CSV with 'input_text' column")
    parser.add_argument("--output", help="Save report to this file")
    parser.add_argument("--max_len", type=int, default=MAX_LEN)
    parser.add_argument("--max_samples", type=int, default=20)
    args = parser.parse_args()

    if not args.text and not args.input_file:
        parser.error("Provide --text or --input_file")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForTokenClassification.from_pretrained(args.model_dir).to(device)
    model.eval()

    texts: list[str] = []
    if args.text:
        texts.append(args.text)
    if args.input_file:
        df = pd.read_csv(args.input_file)
        texts.extend(df["input_text"].tolist()[:args.max_samples])

    for i, text in enumerate(texts, 1):
        preds = predict_with_confidence(text, model, tokenizer, args.max_len, device)
        print(f"\n{'=' * 60}")
        print(f"  Sample {i}")
        print(f"{'=' * 60}")
        print(format_single_result(text, preds))

    if args.output:
        save_report(texts, model, tokenizer, args.output, args.max_len)


if __name__ == "__main__":
    main()

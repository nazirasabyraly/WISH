"""evaluate.py — scoring + visual reconstruction of predictions."""

from __future__ import annotations

from sklearn.metrics import f1_score, classification_report

from .config import SCORED_LABELS, ID2LABEL, LABEL_LIST


def compute_macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    """Macro F1 over COMMA/PERIOD/QUESTION only (O excluded)."""
    return f1_score(
        y_true, y_pred,
        labels=SCORED_LABELS,
        average="macro",
        zero_division=0,
    )


def per_class_f1(y_true: list[str], y_pred: list[str]) -> dict[str, float]:
    """F1 for each scored label: {"COMMA": 0.xx, "PERIOD": 0.xx, "QUESTION": 0.xx}"""
    scores = f1_score(
        y_true, y_pred,
        labels=SCORED_LABELS,
        average=None,
        zero_division=0,
    )
    return {label: float(score) for label, score in zip(SCORED_LABELS, scores)}


def full_report(y_true: list[str], y_pred: list[str]) -> str:
    """Full sklearn classification report."""
    return classification_report(y_true, y_pred, labels=LABEL_LIST, zero_division=0)


def compute_metrics_for_trainer(eval_pred) -> dict[str, float]:
    """Metric callback for HuggingFace Trainer. Flattens predictions, skips -100 positions."""
    import numpy as np

    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    y_true: list[str] = []
    y_pred: list[str] = []

    for pred_row, label_row in zip(preds, labels):
        for p, l in zip(pred_row, label_row):
            if l != -100:
                y_true.append(ID2LABEL[l])
                y_pred.append(ID2LABEL[p])

    macro = compute_macro_f1(y_true, y_pred)
    per = per_class_f1(y_true, y_pred)

    return {
        "macro_f1":    macro,
        "f1_comma":    per["COMMA"],
        "f1_period":   per["PERIOD"],
        "f1_question": per["QUESTION"],
    }


# punctuation reconstruction

LABEL_TO_PUNCT = {
    "O":        "",
    "COMMA":    ",",
    "PERIOD":   ".",
    "QUESTION": "?",
}


def render_predictions(input_text: str, labels: str) -> str:
    """Rebuild punctuated text from words + labels.

    "сәлем менің атым бақыт" + "COMMA O O PERIOD" → "Сәлем, менің атым бақыт."
    """
    words = input_text.split()
    label_list = labels.split()
    parts: list[str] = []
    capitalise_next = True

    for word, label in zip(words, label_list):
        display = word.capitalize() if capitalise_next else word
        punct = LABEL_TO_PUNCT.get(label, "")
        parts.append(display + punct)
        capitalise_next = label in ("PERIOD", "QUESTION")

    return " ".join(parts)

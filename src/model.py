"""model.py — model factory + weighted trainer for class imbalance."""

from __future__ import annotations

import torch
from torch import nn
from transformers import (
    AutoModelForTokenClassification,
    Trainer,
    TrainingArguments,
)

from .config import (
    CLASS_WEIGHTS, ID2LABEL, LABEL2ID, MODEL_NAME, NUM_LABELS,
    BATCH_SIZE_TRAIN, BATCH_SIZE_EVAL, NUM_EPOCHS,
    LEARNING_RATE, WEIGHT_DECAY, WARMUP_RATIO, SEED,
)


def create_model(model_name: str = MODEL_NAME, num_labels: int = NUM_LABELS):
    """Load backbone and attach 4-class token classification head.
    Works with HuggingFace names and local checkpoint paths.
    """
    return AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,  # throws away old head, keeps backbone
    )


class WeightedTrainer(Trainer):
    """Trainer with class-weighted loss so rare labels get more attention."""

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        weights = torch.tensor(CLASS_WEIGHTS, dtype=torch.float, device=logits.device)
        loss = nn.CrossEntropyLoss(weight=weights, ignore_index=-100)(
            logits.view(-1, model.config.num_labels),
            labels.view(-1),
        )
        return (loss, outputs) if return_outputs else loss


def get_training_args(output_dir: str = "./kaznerd_punct") -> TrainingArguments:
    """Training args tuned for punctuation task."""
    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE_TRAIN,
        per_device_eval_batch_size=BATCH_SIZE_EVAL,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        lr_scheduler_type="cosine",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        fp16=True,
        logging_steps=100,
        report_to="none",
        seed=SEED,
    )

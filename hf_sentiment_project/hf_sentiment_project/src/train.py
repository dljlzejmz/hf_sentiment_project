"""
train.py
--------
Fine-tunes DistilBERT for binary sentiment classification on the
Rotten Tomatoes dataset using the Hugging Face `Trainer` API.

Run:
    python src/train.py
"""

import json
import os

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, Trainer, TrainingArguments

from data import MODEL_NAME, load_and_tokenize

OUTPUT_DIR = "outputs/sentiment-distilbert"
ID2LABEL = {0: "negative", 1: "positive"}
LABEL2ID = {"negative": 0, "positive": 1}


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds),
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    tokenized, tokenizer = load_and_tokenize()

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID,
    )

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=3,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=50,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    test_results = trainer.evaluate(tokenized["test"])
    print("Test set results:", test_results)

    # Save the final model + tokenizer so app.py / api.py / predict.py can load it
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    with open(f"{OUTPUT_DIR}/test_results.json", "w") as f:
        json.dump(test_results, f, indent=2)

    print(f"\nModel + tokenizer saved to {OUTPUT_DIR}/")
    print("Next: python src/evaluate_compare.py  (compares vs. an off-the-shelf model)")


if __name__ == "__main__":
    main()

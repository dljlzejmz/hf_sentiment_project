"""
evaluate_compare.py
--------------------
Compares two models on the SAME held-out test set:
  1. An off-the-shelf pretrained sentiment model (zero-shot on this dataset —
     never saw Rotten Tomatoes reviews during its own training)
  2. Our DistilBERT model after fine-tuning on Rotten Tomatoes

This is the "before vs after fine-tuning" comparison that demonstrates WHY
fine-tuning matters, with real numbers rather than a vague claim.

Run AFTER train.py:
    python src/evaluate_compare.py
"""

import json

from datasets import load_dataset
from sklearn.metrics import accuracy_score, classification_report, f1_score
from transformers import pipeline

FINE_TUNED_DIR = "outputs/sentiment-distilbert"
OFF_THE_SHELF_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"


def run_pipeline_eval(model_path, texts, label_map, batch_size=32):
    clf = pipeline("sentiment-analysis", model=model_path, tokenizer=model_path)
    raw_results = clf(texts, truncation=True, batch_size=batch_size)
    return [label_map[r["label"]] for r in raw_results]


def report(name, labels, preds):
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds)
    print(f"\n=== {name} ===")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1:       {f1:.4f}")
    print(classification_report(labels, preds, target_names=["negative", "positive"]))
    return {"accuracy": acc, "f1": f1}


def main():
    test_set = load_dataset("rotten_tomatoes")["test"]
    texts = test_set["text"]
    labels = test_set["label"]

    # Off-the-shelf model's labels are "NEGATIVE"/"POSITIVE" (uppercase, SST-2 convention)
    off_the_shelf_preds = run_pipeline_eval(
        OFF_THE_SHELF_MODEL, texts, {"NEGATIVE": 0, "POSITIVE": 1}
    )
    off_the_shelf_metrics = report("Off-the-shelf pretrained (zero-shot)", labels, off_the_shelf_preds)

    # Our fine-tuned model was saved with id2label = {0: "negative", 1: "positive"}
    finetuned_preds = run_pipeline_eval(
        FINE_TUNED_DIR, texts, {"negative": 0, "positive": 1}
    )
    finetuned_metrics = report("Fine-tuned on Rotten Tomatoes", labels, finetuned_preds)

    summary = {
        "off_the_shelf_zero_shot": off_the_shelf_metrics,
        "fine_tuned": finetuned_metrics,
        "f1_improvement": finetuned_metrics["f1"] - off_the_shelf_metrics["f1"],
    }
    with open(f"{FINE_TUNED_DIR}/comparison_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nF1 improvement from fine-tuning: {summary['f1_improvement']:+.4f}")


if __name__ == "__main__":
    main()

"""
predict.py
----------
Quick CLI to try the fine-tuned model on a single piece of text.

Usage:
    python src/predict.py "This movie was absolutely wonderful!"
"""

import sys

from transformers import pipeline

MODEL_DIR = "outputs/sentiment-distilbert"


def main():
    text = " ".join(sys.argv[1:]) or "This movie was absolutely wonderful!"
    classifier = pipeline("sentiment-analysis", model=MODEL_DIR, tokenizer=MODEL_DIR)
    result = classifier(text)[0]
    print(f"Text:       {text}")
    print(f"Prediction: {result['label']}  (confidence: {result['score']:.4f})")


if __name__ == "__main__":
    main()

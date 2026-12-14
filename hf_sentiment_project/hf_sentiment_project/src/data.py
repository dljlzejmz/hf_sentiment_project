"""
data.py
-------
Loads the Rotten Tomatoes sentiment dataset (binary: positive/negative movie
reviews, ~8.5k train / 1k val / 1k test — small and fast enough to fine-tune
DistilBERT on a single GPU in a few minutes) and tokenizes it with the
DistilBERT tokenizer.
"""

from datasets import load_dataset
from transformers import AutoTokenizer

MODEL_NAME = "distilbert-base-uncased"
DATASET_NAME = "rotten_tomatoes"


def load_and_tokenize(dataset_name: str = DATASET_NAME,
                       model_name: str = MODEL_NAME,
                       max_length: int = 128):
    raw = load_dataset(dataset_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize_fn(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length",
                          max_length=max_length)

    tokenized = raw.map(tokenize_fn, batched=True)
    tokenized = tokenized.rename_column("label", "labels")
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    return tokenized, tokenizer

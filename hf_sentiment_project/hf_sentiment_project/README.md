# Movie Review Sentiment Analysis — Fine-Tuned DistilBERT (Hugging Face)

A real NLP project using the **Hugging Face ecosystem** end-to-end:
`datasets` → `transformers` (tokenizer + `Trainer`) → fine-tuning →
evaluation **against an off-the-shelf model** → deployment as a
**Hugging Face Space** (Gradio) and as a **REST API** (FastAPI).

## Why this project

Rather than just calling a pretrained pipeline, this repo:

1. **Fine-tunes** `distilbert-base-uncased` on the Rotten Tomatoes dataset
   (short movie review snippets, binary positive/negative)
2. **Proves fine-tuning helped** with a direct before/after comparison:
   the same test set is scored by (a) an off-the-shelf pretrained sentiment
   model that never saw this dataset, and (b) our fine-tuned model
3. **Deploys** the result two ways: a public Hugging Face Space (Gradio UI)
   and a plain REST API (FastAPI) — showing you can ship a model, not just
   train one

## Project structure

```
hf_sentiment_project/
├── src/
│   ├── data.py                # loads + tokenizes Rotten Tomatoes dataset
│   ├── train.py                # fine-tunes DistilBERT with Trainer API
│   ├── evaluate_compare.py     # off-the-shelf vs fine-tuned comparison
│   └── predict.py              # quick CLI single-text prediction
├── app.py                      # Gradio app — entry point for HF Spaces
├── api.py                      # FastAPI alternative (plain REST API)
├── outputs/                    # created when you run train.py
│   └── sentiment-distilbert/   # saved fine-tuned model + tokenizer
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt

# 1. Fine-tune DistilBERT on Rotten Tomatoes (downloads dataset + base model)
python src/train.py

# 2. Compare: off-the-shelf pretrained model vs our fine-tuned model
python src/evaluate_compare.py

# 3. Try it on your own text
python src/predict.py "This movie completely blew me away."

# 4. Run the Gradio demo locally
python app.py

# 5. Or run the REST API locally
uvicorn api:app --reload --port 8000
```

> **Note:** this repo was written and syntax-checked in an environment
> without internet access / a GPU at authoring time (so the Hugging Face
> Hub and dataset downloads couldn't be reached). Run it once yourself —
> `train.py` will take a few minutes on a free Colab/Kaggle GPU — to
> populate `outputs/sentiment-distilbert/comparison_results.json` with your
> own real accuracy/F1 numbers for the README table below.

## Results (fill in after running `evaluate_compare.py`)

| Model | Accuracy | F1 |
|---|---|---|
| Off-the-shelf pretrained (zero-shot, never saw this data) | _run script_ | _run script_ |
| **Fine-tuned on Rotten Tomatoes** | _run script_ | _run script_ |

The gap between the two rows is the actual, measured value fine-tuning
added — a much stronger portfolio claim than "I fine-tuned a model."

## Deploying to Hugging Face Spaces

1. Push the fine-tuned model to the Hub so the Space can load it without
   needing your local `outputs/` folder:
   ```python
   # add to the end of src/train.py, or run separately
   trainer.push_to_hub("your-username/sentiment-distilbert")
   tokenizer.push_to_hub("your-username/sentiment-distilbert")
   ```
2. Create a new Space at huggingface.co/new-space with SDK = **Gradio**.
3. In `app.py`, set `MODEL_PATH = "your-username/sentiment-distilbert"`.
4. Push `app.py` and `requirements.txt` to the Space's git repo (Spaces are
   just git repos). The Space builds automatically and gives you a public
   URL plus an embeddable widget for your portfolio site / LinkedIn.

## Deploying the REST API

`api.py` is a plain FastAPI app — deployable on Render, Railway, Fly.io, a
VPS, or in a Docker container (`uvicorn api:app --host 0.0.0.0 --port 8000`).
Example request once deployed:

```bash
curl -X POST https://your-api-url/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "This movie was fantastic!"}'
```

## Key techniques demonstrated

- Hugging Face `datasets` for loading and the `transformers` `Trainer` API
  for fine-tuning (the standard, production-realistic way to fine-tune)
- Custom `compute_metrics` (accuracy + F1, appropriate for a classification
  task) instead of relying on default loss-only reporting
- A rigorous **before/after fine-tuning comparison** against a real
  off-the-shelf model, not just a single number in isolation
- `id2label` / `label2id` set explicitly for clean, human-readable model
  outputs (no `LABEL_0`/`LABEL_1`)
- Two deployment paths: Hugging Face Spaces (Gradio) and a framework-
  agnostic REST API (FastAPI) — relevant to how NLP models actually ship
  in industry

## Possible extensions

- Swap `rotten_tomatoes` for a document-QA dataset (e.g. SQuAD) and build
  the "chatbot that answers questions about documents" variant instead
- Add a multilingual model (e.g. `distilbert-base-multilingual-cased` or
  an Arabic model like `aubmindlab/bert-base-arabertv2`) for Arabic/English
  sentiment or summarization
- Try `LoRA`/`PEFT` for parameter-efficient fine-tuning on a larger model
- Add response streaming and a chat-style interface for a QA/chatbot variant

---
*Built as part of an AI/ML portfolio — Hugging Face Transformers, fine-tuning, model deployment.*

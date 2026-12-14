"""
app.py
------
Gradio demo app — this is the file Hugging Face Spaces runs directly.

Deploying to Hugging Face Spaces:
    1. Create a new Space at https://huggingface.co/new-space, SDK = "Gradio"
    2. Push the fine-tuned model to the Hub (recommended), e.g.:
         from huggingface_hub import HfApi
         # or: trainer.push_to_hub() at the end of src/train.py
       Then set MODEL_PATH below to "your-username/sentiment-distilbert"
       OR
       simply upload the outputs/sentiment-distilbert/ folder's files into
       the Space repo and keep MODEL_PATH as a local folder name.
    3. Push this app.py + requirements.txt to the Space's git repo.
    4. The Space builds automatically and gives you a public URL + embeddable widget.

Run locally first to test:
    python app.py
"""

import gradio as gr
from transformers import pipeline

# Change this to "your-username/sentiment-distilbert" once you push the
# fine-tuned model to the Hugging Face Hub.
MODEL_PATH = "outputs/sentiment-distilbert"

classifier = pipeline("sentiment-analysis", model=MODEL_PATH, tokenizer=MODEL_PATH)


def predict_sentiment(text: str):
    if not text or not text.strip():
        return {"negative": 0.0, "positive": 0.0}

    result = classifier(text)[0]
    label = result["label"].lower()
    score = float(result["score"])
    other_label = "positive" if label == "negative" else "negative"
    return {label: score, other_label: 1.0 - score}


demo = gr.Interface(
    fn=predict_sentiment,
    inputs=gr.Textbox(lines=3, placeholder="Enter a movie review...", label="Review text"),
    outputs=gr.Label(num_top_classes=2, label="Predicted sentiment"),
    title="🎬 Movie Review Sentiment Classifier",
    description=(
        "A DistilBERT model fine-tuned on the Rotten Tomatoes dataset "
        "(short movie review snippets). Enter a review and get a "
        "positive/negative sentiment prediction with confidence scores."
    ),
    examples=[
        ["This film was a masterpiece from start to finish."],
        ["I wanted my two hours back. Painfully boring."],
        ["It had its moments, but overall felt uneven."],
    ],
)

if __name__ == "__main__":
    demo.launch()

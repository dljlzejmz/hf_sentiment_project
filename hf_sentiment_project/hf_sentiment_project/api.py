"""
api.py
------
A minimal FastAPI alternative to app.py, for deploying the model as a plain
REST API (e.g. on Render, Railway, a VPS, or Docker) instead of a Hugging
Face Space / Gradio UI.

Run locally:
    uvicorn api:app --reload --port 8000

Then:
    curl -X POST http://localhost:8000/predict \
         -H "Content-Type: application/json" \
         -d '{"text": "This movie was fantastic!"}'
"""

from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

MODEL_PATH = "outputs/sentiment-distilbert"

app = FastAPI(
    title="Sentiment Analysis API",
    description="DistilBERT fine-tuned on Rotten Tomatoes movie reviews.",
)

classifier = pipeline("sentiment-analysis", model=MODEL_PATH, tokenizer=MODEL_PATH)


class TextRequest(BaseModel):
    text: str


class PredictionResponse(BaseModel):
    label: str
    score: float


@app.get("/")
def root():
    return {"message": "Sentiment Analysis API is running. POST text to /predict"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: TextRequest):
    result = classifier(request.text, truncation=True)[0]
    return PredictionResponse(label=result["label"], score=float(result["score"]))

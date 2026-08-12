"""Loads the fine-tuned DistilBERT classifier and exposes classify()."""
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_PATH = "app/model_weights"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()  # inference mode: disables dropout, no gradient tracking needed


def classify(prompt: str) -> int:
    """Returns 0 (simple) or 1 (complex) for the given prompt."""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    return torch.argmax(outputs.logits, dim=-1).item()

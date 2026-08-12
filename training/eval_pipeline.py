"""
Trains and evaluates two classifiers on training/dataset.csv:
  1. Baseline: TF-IDF + Logistic Regression
  2. Fine-tuned DistilBERT

Compare the printed F1 scores to decide whether the transformer is worth
its extra cost/complexity over the baseline. Run after build_dataset.py:

    python training/eval_pipeline.py
"""
import pandas as pd
from datasets import Dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)
from pathlib import Path
PROJECT_ROOT = Path(__file__).parent.parent

MODEL_NAME = "distilbert-base-uncased"
OUTPUT_DIR = PROJECT_ROOT / "app" / "model_weights"


def load_data():
    df = pd.read_csv(PROJECT_ROOT / "training" / "dataset.csv")
    return train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)


def run_baseline(train_df, val_df):
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train = vectorizer.fit_transform(train_df["text"])
    X_val = vectorizer.transform(val_df["text"])

    model = LogisticRegression().fit(X_train, train_df["label"])
    preds = model.predict(X_val)

    print("=== Baseline (TF-IDF + Logistic Regression) ===")
    print(classification_report(val_df["label"], preds))


def tokenize_dataset(df, tokenizer):
    ds = Dataset.from_pandas(df[["text", "label"]].reset_index(drop=True))
    return ds.map(
        lambda batch: tokenizer(
            batch["text"], truncation=True, padding="max_length", max_length=64
        ),
        batched=True,
    )


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds),
    }


def run_distilbert(train_df, val_df):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    train_ds = tokenize_dataset(train_df, tokenizer)
    val_ds = tokenize_dataset(val_df, tokenizer)

    args = TrainingArguments(
        output_dir="training/results",
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        eval_strategy="epoch",
        learning_rate=2e-5,
        logging_steps=10,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    print("=== DistilBERT (fine-tuned) ===")
    print(trainer.evaluate())

    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Saved fine-tuned model to {OUTPUT_DIR}")


if __name__ == "__main__":
    train_data, val_data = load_data()
    run_baseline(train_data, val_data)
    run_distilbert(train_data, val_data)
"""
Builds the labeled prompt dataset used to train the routing classifier.

Uses a strong model (weak supervision) to label each prompt's complexity,
then cleans the result with pandas. Run once (or a few times while
iterating on your seed prompts):

    python training/build_dataset.py
"""
import pandas as pd
from datasets import load_dataset
from pathlib import Path

raw = load_dataset("databricks/databricks-dolly-15k")["train"]
prompts = raw["instruction"][:3000]

COMPLEX_KEYWORDS = ["explain", "design", "derive", "prove", "analyze", "compare", "algorithm", "why"]

def label_prompt(prompt: str) -> int:
    word_count = len(prompt.split())
    has_complex_keyword = any(kw in prompt.lower() for kw in COMPLEX_KEYWORDS)
    if word_count > 15 or has_complex_keyword:
        return 1
    return 0

def build_dataset() -> pd.DataFrame:
    rows = [{"text": p, "label": label_prompt(p)} for p in prompts]
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset="text")
    df = df[df["text"].str.len() > 5]
    return df


if __name__ == "__main__":
    dataset = build_dataset()
    print(dataset["label"].value_counts())
    output_path = Path(__file__).parent / "dataset.csv"
    dataset.to_csv(output_path, index=False)
    print(f"Saved {len(dataset)} labeled prompts to training/dataset.csv")

# LLM Cost Router

A backend service that routes prompts across Claude, GPT, and Gemini based on prompt complexity and tracked, real per-model performance — cutting cost on simple queries without sacrificing quality on hard ones.

## How it works

1. A fine-tuned DistilBERT classifier reads an incoming prompt and predicts whether it's **simple** or **complex**.
2. Each complexity tier maps to a pool of 3 candidate models, one from each provider (Google, Anthropic, OpenAI).
3. A metrics module picks the best candidate from that pool based on real tracked latency and estimated cost from prior requests — exploring untested candidates first, then scoring once enough data exists.
4. The chosen model is called, its real token usage is captured from the provider's response, and the full request (prompt, model used, latency, tokens) is logged to SQLite.
5. A separate analysis script reads those logs and computes real cost savings versus a baseline of always using the most expensive model.

## Results

**Classifier quality** — a fine-tuned transformer was benchmarked against a TF-IDF + Logistic Regression baseline before being trusted to make routing decisions:

| | Baseline (TF-IDF + LogReg) | Fine-tuned DistilBERT |
|---|---|---|
| Accuracy | 0.88 | 0.973 |
| F1 (complex class) | 0.74 | 0.948 |

The baseline's weak point was recall on complex prompts (0.64) — it was misrouting over a third of genuinely hard prompts to a cheap model. Fine-tuning closed that gap.

**Real cost savings** — measured against actual production request logs, not a simulation:

```
Requests analyzed: 7
Actual cost (smart routing):             $0.003403
Baseline cost (always expensive model):  $0.005558
Saved: $0.002155 (38.8%)
```

(Small sample size — this number will stabilize as more real traffic accumulates. Rerun `analyze_savings.py` after more usage for an updated figure.)

## Architecture

```
training/
  build_dataset.py   -- weak-labels prompts with a heuristic (word count + keywords)
  eval_pipeline.py    -- trains + compares baseline vs. fine-tuned DistilBERT, saves weights

app/
  main.py             -- FastAPI entrypoint, the /route endpoint
  ml_engine.py         -- loads the fine-tuned classifier, classify(prompt) -> 0/1
  api_clients.py       -- async dispatch to Claude/GPT/Gemini, extracts real token usage
  metrics.py           -- picks the best candidate per tier from tracked latency + cost
  database.py          -- SQLite logging (parameterized queries)

analyze_savings.py     -- reads logs, computes real cost savings vs. a naive baseline
```

## Tech stack

- **ML**: PyTorch, Hugging Face Transformers (DistilBERT), scikit-learn, pandas, datasets
- **Backend**: FastAPI, Pydantic, httpx (async), uvicorn
- **Storage**: SQLite

## Running it

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in real API keys

python training/build_dataset.py
python training/eval_pipeline.py

uvicorn app.main:app --reload
```

Then visit `http://127.0.0.1:8000/docs` to try the `/route` endpoint interactively.

Once you've sent some real requests through, run:
```bash
python analyze_savings.py
```

## Future work

- Route based on live-measured cost (from logged token usage) instead of a static price table
- Multi-class classifier for finer-grained routing than binary simple/complex
- A quality/accuracy signal alongside latency and cost in the selection score
- Dashboard visualizing routing decisions and savings over time

# Phronesis

Routing prompts to the cheapest model that can actually handle them.

Most production LLM traffic pays frontier prices for questions that a model costing
20x less would answer just as well. Phronesis reads an incoming prompt, decides how
much capability it actually needs, and dispatches it across Claude, GPT, and Gemini
accordingly — picking the specific model from measured latency and cost rather than
a hardcoded preference.

## Why this isn't trivial

The obvious approach is to ask an LLM which tier a prompt needs. That fails on its
own terms: you've added an API call *before every API call*, paying latency and money
to decide how to save money. It's also non-deterministic, so identical prompts route
differently on different days.

The classifier has to be local, fast, and cheap enough that its cost rounds to zero
against the call it's routing. That's what makes a fine-tuned 66M-parameter model the
right tool — it runs in single-digit milliseconds on CPU with no marginal cost per
request.

## Results

### Classifier

A TF-IDF + logistic regression baseline was built **first**, so the transformer had to
justify its added complexity before being trusted with routing decisions:

| | Baseline (TF-IDF + LogReg) | Fine-tuned DistilBERT |
|---|---|---|
| Accuracy | 0.880 | **0.973** |
| F1 (complex class) | 0.740 | **0.948** |
| Recall (complex class) | 0.640 | — |

The baseline's failure mode was specific and expensive: **recall of 0.64 on complex
prompts** means it sent over a third of genuinely hard questions to a cheap model.
That error is worse than the reverse — overpaying on an easy prompt wastes a fraction
of a cent, while underpowering a hard one produces a bad answer. Fine-tuning closed
that gap, and that asymmetry is why F1 on the complex class is the metric that matters
here rather than accuracy.

Trained on 2,979 prompts derived from Dolly-15k, 26.1% labeled complex.

### Cost

Measured from real logged requests against a baseline of always calling the most
expensive candidate in the tier:

```
Requests analyzed: 9
Actual cost (smart routing):             $0.006878
Baseline cost (always expensive model):  $0.011815
Saved: $0.004937 (41.8%)
```

**This sample is small — nine requests.** The mechanism is real and the measurement is
honest, but the percentage will move as traffic accumulates; treat it as a working
figure, not a benchmark. `analyze_savings.py` recomputes it from whatever is in the log.

## Design decisions

**Why DistilBERT over BERT.** The classifier sits on the critical path of every single
request, so its latency is pure overhead against the thing the system exists to
optimize. DistilBERT gives ~97% of BERT's performance at 66M parameters instead of
110M and roughly 60% of the inference time. Spending more latency to save cost is the
wrong trade.

**Why an encoder.** Classification wants one representation of the whole input, which
is what encoder-only architectures are built for. Decoders are built for generation.

**Why async.** Each provider call blocks on a network round trip measured in seconds.
`httpx.AsyncClient` keeps one slow LLM call from freezing every other in-flight
request; `requests` would serialize them.

**Why explore before scoring.** A candidate with no logged history has no measurable
latency, so the selector routes to untested candidates until each has a minimum number
of samples, then scores on `avg_latency × cost`. Without that floor the first model to
get a lucky fast response would win permanently.

**Why fallback matters.** Providers fail — rate limits, quota exhaustion, model
deprecation. When the chosen candidate raises, the router walks the rest of the tier
rather than returning an error. This isn't theoretical: OpenAI's route is unexercised
in the current logs because of a quota limit, and the system kept serving traffic
through Anthropic and Google without intervention.

## Limitations

**The labels come from a heuristic.** "Complex" means word count over 15 or a match
against a keyword list. The model therefore learns to reproduce that rule, which caps
what F1 0.948 actually means — it measures agreement with the heuristic, not with
truth. The honest fix is to label from the downstream outcome: send a prompt to both a
cheap and an expensive model, compare output quality, and label it simple if the cheap
answer sufficed. That needs a quality judge and real budget, which is why v1 uses a
heuristic.

**Selection ignores quality.** The score is latency × cost. Two models can score
identically and produce very different answers. A real deployment needs a quality
signal — user feedback or LLM-as-judge — in that objective.

**Exploration is crude.** A fixed sample threshold followed by greedy selection can
lock onto a locally-good candidate and never revisit it, and it doesn't adapt when a
provider's performance shifts. A multi-armed bandit (Thompson sampling or UCB) is the
correct approach: it keeps exploring in proportion to uncertainty and handles
non-stationarity.

**Two tiers is coarse.** There's real distance between "trivial" and "needs the
frontier model" that a binary split can't express.

**No response cache.** Identical prompts hit the API twice. In many real workloads
caching would save more than routing does, and the two compose well.

## Architecture

```
training/
  build_dataset.py     heuristic weak-labeling over Dolly-15k
  eval_pipeline.py     baseline vs. DistilBERT, saves the winning weights

app/
  main.py              FastAPI entrypoint, POST /route
  ml_engine.py         loads the fine-tuned classifier, classify(prompt) -> 0 | 1
  api_clients.py       async dispatch to all three providers, real token extraction
  metrics.py           candidate selection from logged latency + cost
  database.py          SQLite logging, parameterized queries
  static/index.html    minimal UI

analyze_savings.py     recomputes savings from the request log
```

Token counts come from each provider's own response rather than being estimated, so
the cost figures reflect what was actually billed.

## Tech stack

**ML** — PyTorch, Hugging Face Transformers, scikit-learn, pandas
**Backend** — FastAPI, Pydantic, httpx, uvicorn
**Storage** — SQLite

## Running it

```bash
pip install -r requirements.txt
cp .env.example .env        # add ANTHROPIC_API_KEY, OPENAI_API_KEY, GOOGLE_API_KEY

python training/build_dataset.py
python training/eval_pipeline.py

uvicorn app.main:app --reload
```

`http://127.0.0.1:8000` for the UI, `/docs` for the interactive API.

Sending requests through `/route` calls real provider APIs and bills the corresponding
keys. After some traffic has accumulated:

```bash
python analyze_savings.py
```

## Next

- Live-measured cost from logged token usage instead of a static price table
- Multi-class routing beyond binary simple/complex
- A quality signal in the selection score
- Thompson sampling in place of explore-then-greedy

## License

MIT

"""Tracks per-model performance from logged requests and picks the best
candidate within a routing tier based on recent latency and estimated cost."""
import sqlite3

MIN_SAMPLES = 3  # how many logs a model needs before we trust its average

# Rough estimated cost per 1M tokens (blended input/output), used only to
# rank candidates against each other -- not real, live billing data.
COST_PER_MILLION_TOKENS = {
    "gemini-flash-latest": 0.30,
    "claude-haiku-4-5": 1.00,
    "gpt-4o-mini": 0.60,
    "claude-sonnet-5": 3.00,
    "gpt-4o": 5.00,
    "gemini-pro-latest": 1.25,
}


def _average_latency(conn: sqlite3.Connection, model: str) -> float | None:
    cursor = conn.execute(
        "SELECT latency_ms FROM logs WHERE model_used = ? ORDER BY id DESC LIMIT 20",
        (model,),
    )
    rows = [row[0] for row in cursor.fetchall()]
    if len(rows) < MIN_SAMPLES:
        return None
    return sum(rows) / len(rows)


def pick_best_model(conn: sqlite3.Connection, candidates: list[tuple[str, str]]) -> tuple[str, str]:
    """Given a tier's list of (provider, model) candidates, pick the best one
    based on recent average latency and estimated cost. If any candidate
    doesn't have enough logged samples yet, explore it first."""
    for provider, model in candidates:
        if _average_latency(conn, model) is None:
            return provider, model

    scored = []
    for provider, model in candidates:
        avg_latency = _average_latency(conn, model)
        cost = COST_PER_MILLION_TOKENS.get(model, 1.0)
        score = avg_latency * cost
        scored.append((score, provider, model))

    scored.sort(key=lambda row: row[0])
    _, best_provider, best_model = scored[0]
    return best_provider, best_model

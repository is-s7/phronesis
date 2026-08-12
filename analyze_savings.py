"""Reads router_db.db and estimates real cost savings from smart routing,
compared to a baseline of always using the most expensive candidate in
each tier. Run after sending some real requests through /route:

    python analyze_savings.py
"""
import sqlite3
from pathlib import Path

from app.api_clients import MODEL_TIERS
from app.metrics import COST_PER_MILLION_TOKENS

DB_PATH = Path(__file__).parent / "router_db.db"


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    price_per_million = COST_PER_MILLION_TOKENS.get(model, 1.0)
    total_tokens = input_tokens + output_tokens
    return (total_tokens / 1_000_000) * price_per_million


def most_expensive_model_for_tier(route_chosen: int) -> str:
    candidates = MODEL_TIERS[route_chosen]
    return max(candidates, key=lambda c: COST_PER_MILLION_TOKENS.get(c[1], 1.0))[1]


def main():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT route_chosen, model_used, input_tokens, output_tokens FROM logs"
    ).fetchall()

    if not rows:
        print("No logged requests found yet -- send some test prompts through /route first.")
        return

    actual_total = 0.0
    baseline_total = 0.0

    for route_chosen, model_used, input_tokens, output_tokens in rows:
        actual_total += estimate_cost(model_used, input_tokens, output_tokens)
        expensive_model = most_expensive_model_for_tier(route_chosen)
        baseline_total += estimate_cost(expensive_model, input_tokens, output_tokens)

    savings = baseline_total - actual_total
    pct_saved = (savings / baseline_total * 100) if baseline_total > 0 else 0

    print(f"Requests analyzed: {len(rows)}")
    print(f"Actual cost (smart routing):             ${actual_total:.6f}")
    print(f"Baseline cost (always expensive model):  ${baseline_total:.6f}")
    print(f"Saved: ${savings:.6f} ({pct_saved:.1f}%)")


if __name__ == "__main__":
    main()

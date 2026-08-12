"""Async HTTP calls that dispatch a prompt to the chosen LLM provider."""
import os

import httpx

from app import metrics

MODEL_TIERS = {
    0: [
        ("google", "gemini-flash-latest"),
        ("anthropic", "claude-haiku-4-5"),
        ("openai", "gpt-4o-mini"),
    ],
    1: [
        ("anthropic", "claude-sonnet-5"),
        ("openai", "gpt-4o"),
        ("google", "gemini-pro-latest"),
    ],
}


async def call_anthropic(prompt: str, model: str) -> tuple[str, int, int]:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": model,
                "max_tokens": 1024,
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        if response.status_code != 200:
            print(response.text)
        response.raise_for_status()
        data = response.json()
        text = data["content"][0]["text"]
        input_tokens = data["usage"]["input_tokens"]
        output_tokens = data["usage"]["output_tokens"]
        return text, input_tokens, output_tokens

async def call_openai(prompt: str, model: str) -> tuple[str, int, int]:
    api_key = os.getenv("OPENAI_API_KEY")
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "content-type": "application/json",
            },
            json={
                "model": model,
                "max_tokens": 1024,
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        response.raise_for_status()
        data = response.json()
        text = data["choices"][0]["message"]["content"]
        input_tokens = data["usage"]["prompt_tokens"]
        output_tokens = data["usage"]["completion_tokens"]
        return text, input_tokens, output_tokens

async def call_google(prompt: str, model: str) -> tuple[str, int, int]:
    api_key = os.getenv("GOOGLE_API_KEY")
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}",
            headers={"content-type": "application/json"},
            json={"contents": [{"parts": [{"text": prompt}]}]},
        )
        response.raise_for_status()
        data = response.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        input_tokens = data["usageMetadata"]["promptTokenCount"]
        output_tokens = data["usageMetadata"]["candidatesTokenCount"]
        return text, input_tokens, output_tokens


PROVIDER_DISPATCH = {
    "anthropic": call_anthropic,
    "openai": call_openai,
    "google": call_google,
}


async def call_llm(prompt: str, route_choice: int, conn) -> tuple[str, str, int, int]:
    """Picks the best candidate for this tier using recent metrics, then tries
    it and falls back to the tier's other candidates if it fails. Returns
    (model_used, response_text, input_tokens, output_tokens)."""
    candidates = MODEL_TIERS[route_choice]
    primary = metrics.pick_best_model(conn, candidates)
    ordered = [primary] + [c for c in candidates if c != primary]

    last_error = None
    for provider, model in ordered:
        handler = PROVIDER_DISPATCH[provider]
        try:
            response_text, input_tokens, output_tokens = await handler(prompt, model)
            return model, response_text, input_tokens, output_tokens
        except Exception as exc:
            print(f"{provider}/{model} failed ({exc}), falling back to next candidate")
            last_error = exc

    raise last_error

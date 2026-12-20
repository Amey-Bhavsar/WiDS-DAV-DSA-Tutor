"""A thin wrapper around any OpenAI-compatible chat API.

Every LLM call in this project goes through `chat()`. Keeping it in one place means
that later we can log cost/latency, cache answers or swap providers in one line.
"""
from __future__ import annotations

import time

from tutor import config

_client = None
LOG: list[dict] = []


def get_client():
    """Create the API client once and reuse it."""
    global _client
    if _client is None:
        from openai import OpenAI

        if not config.LLM_API_KEY and "localhost" not in config.LLM_BASE_URL:
            raise RuntimeError(
                "LLM_API_KEY is not set. Copy .env.example to .env and fill it in "
                "(see setup/setup_guide.md)."
            )
        _client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY or "ollama")
    return _client


def chat(messages: list[dict], model: str | None = None, temperature: float = 0.0,
         max_tokens: int = 800, retries: int = 3) -> str:
    """Send a list of chat messages and return the assistant's reply as a string.

    messages: e.g. [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]
    """
    model = model or config.LLM_MODEL
    if not model:
        raise RuntimeError("LLM_MODEL is not set in your .env")
    client = get_client()
    attempts = max(1, retries)
    for attempt in range(attempts):
        t0 = time.perf_counter()
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            elapsed = time.perf_counter() - t0
            usage = getattr(response, "usage", None)
            LOG.append({
                "model": model,
                "latency_s": elapsed,
                "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage else None,
                "completion_tokens": getattr(usage, "completion_tokens", None) if usage else None,
            })
            content = response.choices[0].message.content
            return content if content is not None else ""
        except Exception:
            if attempt == attempts - 1:
                raise
            time.sleep(5 * (2 ** attempt))


def summary() -> dict:
    """Print and return aggregate stats over LOG."""
    n = len(LOG)
    if n == 0:
        print("No LLM calls logged yet.")
        return {"calls": 0, "avg_latency_s": 0.0, "total_prompt_tokens": 0, "total_completion_tokens": 0}
    avg_lat = sum(r["latency_s"] for r in LOG) / n
    prompt_toks = sum(r["prompt_tokens"] or 0 for r in LOG)
    comp_toks = sum(r["completion_tokens"] or 0 for r in LOG)
    print(f"Calls: {n} | Avg latency: {avg_lat:.2f}s | "
          f"Total tokens: {prompt_toks + comp_toks} (prompt={prompt_toks}, completion={comp_toks})")
    return {
        "calls": n,
        "avg_latency_s": avg_lat,
        "total_prompt_tokens": prompt_toks,
        "total_completion_tokens": comp_toks,
    }


def ask(question: str, system: str = "You are a helpful tutor for data structures and algorithms.") -> str:
    """Convenience: one question in, one answer out."""
    return chat([{"role": "system", "content": system}, {"role": "user", "content": question}])

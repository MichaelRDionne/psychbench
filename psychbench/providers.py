"""Optional stdlib-only GA provider adapters with holdout egress guard."""
from __future__ import annotations

import json
import os
import time
import urllib.request
from typing import Any


def ensure_egress_allowed(split: str) -> None:
    """Block accidental transmission of private held_out charts to external APIs."""
    if split == "held_out" and os.environ.get("PSYCHBENCH_ALLOW_HOLDOUT") != "1":
        raise RuntimeError(
            "Refusing to send held_out charts to external APIs without PSYCHBENCH_ALLOW_HOLDOUT=1."
        )


def call_provider(model: str, prompt: str, *, split: str = "dev") -> tuple[str, dict[str, Any]]:
    ensure_egress_allowed(split)
    start = time.monotonic()
    if model.startswith(("gpt-", "o1", "o3", "o4")):
        api_key = os.environ["OPENAI_API_KEY"]
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_completion_tokens": 1024,
        }
        if not model.startswith(("o1", "o3", "o4", "gpt-5")):
            payload["temperature"] = 0
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"], {"latency_s": time.monotonic() - start}
    if model.startswith("gemini-"):
        api_key = os.environ["GEMINI_API_KEY"]
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        payload = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0}}
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["candidates"][0]["content"]["parts"][0]["text"], {"latency_s": time.monotonic() - start}
    raise ValueError(f"Unsupported provider model prefix: {model}")

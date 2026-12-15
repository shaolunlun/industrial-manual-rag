"""Smoke-test local Ollama models: speed and how much of the model sits on the GPU.

Usage: uv run python scripts/smoke_test_llm.py qwen3:8b granite4.1:8b

For each model it runs:
  1. a short prompt (generation speed), and
  2. a RAG-sized prompt (~3k tokens of manual text + a question) with an 8k context window,
     because the KV cache for long prompts is what pushes a model off a 6 GB GPU.
After each call it asks Ollama (/api/ps) how many bytes of the loaded model are in VRAM.
Uses Ollama's native API because it returns exact token counts and timings.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx
import pymupdf

OLLAMA = "http://localhost:11434"
ROOT = Path(__file__).resolve().parents[1]
NUM_CTX = int(os.getenv("NUM_CTX", "8192"))


def rag_sized_context(max_chars: int = 12_000) -> str:
    """~3k tokens of real manual text (about 4 characters per token)."""
    with pymupdf.open(ROOT / "data/raw/osha3120_lockout_tagout.pdf") as doc:
        text = "\n".join(page.get_text() for page in doc)
    return text[:max_chars]


def run(model: str, prompt: str, num_ctx: int) -> dict:
    r = httpx.post(
        f"{OLLAMA}/api/chat",
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": False,  # qwen3 has a thinking mode; off for speed (ignored/rejected by others)
            "options": {"num_ctx": num_ctx, "temperature": 0},
        },
        timeout=600,
    )
    if r.status_code == 400 and "think" in r.text:  # model without a thinking mode
        r = httpx.post(
            f"{OLLAMA}/api/chat",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": {"num_ctx": num_ctx, "temperature": 0},
            },
            timeout=600,
        )
    r.raise_for_status()
    return r.json()


def gpu_share(model: str) -> str:
    for m in httpx.get(f"{OLLAMA}/api/ps", timeout=30).json().get("models", []):
        if m["name"] == model or m["model"] == model:
            return f"{m['size_vram'] / m['size']:.0%} on GPU ({m['size'] / 1e9:.1f} GB loaded incl. KV cache)"
    return "not loaded?"


def report(label: str, d: dict) -> None:
    ns = 1e9
    pe_rate = d.get("prompt_eval_count", 0) / (d.get("prompt_eval_duration", 1) / ns)
    ev_rate = d.get("eval_count", 0) / (d.get("eval_duration", 1) / ns)
    print(
        f"  {label:<10} load {d.get('load_duration', 0) / ns:5.1f}s | "
        f"prompt {d.get('prompt_eval_count', 0):5d} tok @ {pe_rate:7.1f} tok/s | "
        f"output {d.get('eval_count', 0):4d} tok @ {ev_rate:5.1f} tok/s | "
        f"total {d.get('total_duration', 0) / ns:5.1f}s"
    )


def main(models: list[str]) -> None:
    short = "In 3 numbered steps, explain how to apply a lockout device to a machine before maintenance."
    long = (
        "Use only the manual excerpt below to answer.\n\n--- EXCERPT ---\n"
        + rag_sized_context()
        + "\n--- END ---\n\nQuestion: What are the steps of an energy control procedure? Answer briefly."
    )
    for model in models:
        print(f"\n== {model} (num_ctx={NUM_CTX})")
        report("short", run(model, short, NUM_CTX))
        report("rag-sized", run(model, long, NUM_CTX))
        print(f"  placement: {gpu_share(model)}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["qwen3:8b"])

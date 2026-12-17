"""Phase 5 queue: everything that can run without internet, one after the other.

    uv run python -u scripts/run_finalists.py            # search setups, then the finalists
    uv run python -u scripts/run_finalists.py --prompt   # and the careful prompt on the winner

Finalists: the baseline again (how much do scores move when nothing changes?); the best search setup
by the rule fixed before the runs (all evidence found at equal text, then MRR); the same with another
number of chunks; and dense-small-512 with 5 chunks, which is as simple as the baseline but gives the
LLM more text. Stopped halfway? Run it again: every step continues where it stopped.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

os.environ["HF_HUB_OFFLINE"] = "1"  # the models are already downloaded

import yaml  # noqa: E402

from rag.compare import summarize_search  # noqa: E402
from rag.evaluate import EXPERIMENTS  # noqa: E402

OTHER_K = {128: 5, 256: 10, 512: 5}  # the same-text numbers are 10, 5 and 3


def run(*args: str) -> None:
    print("\n>>>", *args, flush=True)
    subprocess.run([sys.executable, "-u", "-m", *args], check=True)


def write_config(name: str, setup: dict, k: int, why: str) -> None:
    path = EXPERIMENTS / "configs" / f"{name}.yaml"
    config = {"name": name, **setup, "top_k": k, "min_score": 0.6, "llm": "LLM"}
    if not path.exists():
        path.write_text(f"# {why}\n" + yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def pick(names: list[str]) -> str:
    """`names` from simple to complex. A more complex one must get at least 4 more questions right."""
    right = {}
    for name in names:
        path = EXPERIMENTS / "results" / name / "dev" / "summary.json"
        per_question = json.loads(path.read_text(encoding="utf-8"))["per_question"]
        right[name] = sum(bool(q.get("correct")) for q in per_question.values())
    chosen = names[0]
    for name in names[1:]:
        if right[name] - right[chosen] >= 4:
            chosen = name
    print(f"\ncorrect answers: {right}\nwinner by the rule: {chosen}", flush=True)
    return chosen


def main() -> None:
    run("rag.compare", "search")
    small = "BAAI/bge-small-en-v1.5"
    dense = {"retriever": "dense", "chunk_size": 256, "chunk_overlap": 32, "embedding_model": small}
    write_config("baseline_repeat", dense, 5, "The baseline again, to measure run-to-run noise.")
    run("rag.evaluate", "baseline_repeat")

    best = summarize_search()[0]
    size, k = best["chunk_size"], best["same_text_k"]
    setup = {"retriever": best["retriever"], "chunk_size": size, "chunk_overlap": size // 8,
             "embedding_model": best["embedding_model"], "reranker": best["reranker"]}  # fmt: skip
    bigger = {**dense, "chunk_size": 512, "chunk_overlap": 64}
    finalists = [
        (f"{best['name']}-k{k}", setup, k, "First in the search comparison."),
        ("dense-small-512-k5", bigger, 5, "As simple as the baseline, but twice the text per chunk."),
        (f"{best['name']}-k{OTHER_K[size]}", setup, OTHER_K[size], "The best search, other top-k."),
    ]
    for name, config, top_k, why in finalists:
        write_config(name, config, top_k, why)
        run("rag.evaluate", name)

    first, big, other = (f[0] for f in finalists)
    winner = pick(["baseline", big, first, other])
    if "--prompt" in sys.argv:
        path = EXPERIMENTS / "configs" / f"{winner}.yaml"
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        name = f"{winner}-careful"
        new = EXPERIMENTS / "configs" / f"{name}.yaml"
        new.write_text(f"# {winner} with the second prompt.\n" + yaml.safe_dump(
            {**config, "name": name, "prompt": "careful"}, sort_keys=False), encoding="utf-8")  # fmt: skip
        run("rag.evaluate", name)
    print("\nQUEUE FINISHED", flush=True)


if __name__ == "__main__":
    main()

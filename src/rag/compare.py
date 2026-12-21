"""Comparing configurations on the same questions.

    uv run python -m rag.compare search                     # run the 30 search setups on dev
    uv run python -m rag.compare search --show              # print the saved results again
    uv run python -m rag.compare answers baseline other     # two judged configs, question by question
    uv run python -m rag.compare table                      # experiments/results/table.md

Comparing two averages hides that both configs answered the same questions. So count the questions
that only one of them gets right: if both are equally good, each such question is a coin flip, and
the exact McNemar test gives the chance of a split at least this uneven.

The search comparison needs no LLM. It writes experiments/results/search/dev/setups.jsonl (one line
per setup: chunk ids and scores per question) and summary.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import product
from math import comb

import yaml

from rag.chunk import STANDARD_SIZES
from rag.embed import DEFAULT_MODEL, build_index, load_index
from rag.evaluate import (
    EXPERIMENTS, KS, load_questions, mean, percentile, read_jsonl, retrieval_scores,
)  # fmt: skip
from rag.retrieve import make_retriever

BGE_BASE = "BAAI/bge-base-en-v1.5"
RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"
# Five small chunks hold less text than five big ones, so big chunks would win just by giving the
# LLM more to read. These numbers of chunks hold about the same amount of text.
SAME_TEXT = {128: 10, 256: 5, 512: 3}
OUT = EXPERIMENTS / "results" / "search" / "dev"


def mcnemar(a: list[bool], b: list[bool]) -> tuple[int, int, float]:
    """(questions only a gets right, only b, two-sided exact p-value)."""
    only_a = sum(x and not y for x, y in zip(a, b, strict=True))
    only_b = sum(y and not x for x, y in zip(a, b, strict=True))
    n = only_a + only_b
    tail = sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n
    return only_a, only_b, min(1.0, 2 * tail)


# ---------------------------------------------------------------- search setups


def search_setups() -> list[dict]:
    """3 sizes x (BM25 + 2 models x dense/hybrid) x reranker off/on = 30. BM25 has no model."""
    kinds = [("bm25", None), *product(("dense", "hybrid"), (DEFAULT_MODEL, BGE_BASE))]
    setups = []
    for (size, overlap), (kind, model), reranker in product(
        STANDARD_SIZES.items(), kinds, (None, RERANKER)
    ):
        short = {None: "", DEFAULT_MODEL: "-small", BGE_BASE: "-base"}[model]
        setups.append({
            "name": f"{kind}{short}-{size}{'-rerank' if reranker else ''}",
            "retriever": kind, "chunk_size": size, "chunk_overlap": overlap,
            "embedding_model": model, "reranker": reranker,
        })  # fmt: skip
    return setups


def run_search() -> None:
    questions = [q for q in load_questions("dev") if q["evidence"]]
    for (size, overlap), model in product(STANDARD_SIZES.items(), (DEFAULT_MODEL, BGE_BASE)):
        try:
            load_index(size, overlap, model)
        except (FileNotFoundError, RuntimeError):
            start = time.perf_counter()
            build_index(size, overlap, model)
            print(f"indexed {size} {model} in {time.perf_counter() - start:.0f} s", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "setups.jsonl"
    done = {r["name"] for r in read_jsonl(path)}
    for setup in search_setups():
        if setup["name"] in done:
            continue
        retriever = make_retriever(setup)
        retriever.search("warm up", 1)
        rows = {}
        for q in questions:
            start = time.perf_counter()
            hits = retriever.search(q["question"], max(KS))
            rows[q["id"]] = {
                "seconds": round(time.perf_counter() - start, 3),
                "retrieved": [h.chunk.id for h in hits],
                "tokens": [h.chunk.tokens for h in hits],
            }
        with path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({**setup, "questions": rows}) + "\n")
        print("searched", setup["name"], flush=True)


def summarize_search() -> list[dict]:
    """Scores are computed from the saved chunk ids, so a changed evidence list needs no new run."""
    questions = {q["id"]: q for q in load_questions("dev") if q["evidence"]}
    chunks = {
        c.id: c for size, overlap in STANDARD_SIZES.items()
        for c in make_retriever({"retriever": "bm25", "chunk_size": size, "chunk_overlap": overlap}).chunks
    }  # fmt: skip
    table = []
    for r in read_jsonl(OUT / "setups.jsonl"):
        scores = {
            i: retrieval_scores([chunks[c] for c in row["retrieved"]], questions[i]["evidence"])
            for i, row in r["questions"].items()
        }
        k = SAME_TEXT[r["chunk_size"]]
        seconds = [row["seconds"] for row in r["questions"].values()]
        table.append({
            "name": r["name"],
            **{f: r[f] for f in ("retriever", "chunk_size", "embedding_model", "reranker")},
            "same_text_k": k,
            "all@same_text": mean([s[f"all@{k}"] for s in scores.values()]),
            "hit@same_text": mean([s[f"hit@{k}"] for s in scores.values()]),
            **{m: mean([s[m] for s in scores.values()])
               for m in ("all@3", "all@5", "all@10", "hit@1", "hit@3", "hit@5", "hit@10", "page@5")},
            "mrr@10": mean([s["rr"] for s in scores.values()]),
            "tokens@same_text": round(mean([sum(row["tokens"][:k]) for row in r["questions"].values()])),
            "seconds_p50": percentile(seconds, 50), "seconds_p95": percentile(seconds, 95),
            "missed": sorted(i for i, s in scores.items() if not s[f"all@{k}"]),
        })  # fmt: skip
    return sorted(table, key=lambda r: (-r["all@same_text"], -r["mrr@10"]))


def show_search(table: list[dict]) -> None:
    n = len(load_questions("dev")) - sum(not q["evidence"] for q in load_questions("dev"))
    columns = ("all@same_text", "all@3", "all@5", "all@10", "hit@5", "mrr@10")
    print(f"\n{n} questions; counts are questions with ALL their evidence found")
    print(f"{'setup':26} {'k':>2} {'text':>5} " + " ".join(f"{c:>13}" for c in columns) + "    p50 s")
    for r in table:
        cells = [f"{r[c]:>13.3f}" if c == "mrr@10" else f"{round(r[c] * n):>13}" for c in columns]
        print(f"{r['name']:26} {r['same_text_k']:>2} {r['tokens@same_text']:>5} {' '.join(cells)} {r['seconds_p50']:>8.2f}")  # fmt: skip

    print("\nEach option averaged over all setups that use it (less luck than one setup's score)")
    for factor in ("chunk_size", "embedding_model", "retriever", "reranker"):
        for value in dict.fromkeys(r[factor] for r in table):
            rows = [r for r in table if r[factor] == value]
            if factor == "embedding_model" and value is None:
                continue
            print(f"  {factor:16} {str(value):40} " + "  ".join(
                f"{c} {mean([r[c] for r in rows]):.3f}" for c in ("all@same_text", "all@5", "mrr@10")
            ))  # fmt: skip


# ---------------------------------------------------------------- judged answers


def compare_answers(a: str, b: str, split: str) -> None:
    def load(name: str) -> dict:
        path = EXPERIMENTS / "results" / name / split / "summary.json"
        return json.loads(path.read_text(encoding="utf-8"))["per_question"]

    left, right = load(a), load(b)
    ids = [i for i, v in left.items() if v["type"] != "unanswerable"]
    only_a, only_b, p = mcnemar([left[i]["correct"] for i in ids], [right[i]["correct"] for i in ids])
    total = [sum(side[i]["correct"] for i in ids) for side in (left, right)]
    print(f"{a}: {total[0]}/{len(ids)} correct | {b}: {total[1]}/{len(ids)} correct")
    print(f"only {a}: {only_a} | only {b}: {only_b} | exact McNemar p = {p:.2f}")
    for i in left:
        l, r = left[i], right[i]
        if l.get("correct") != r.get("correct") or bool(l["refusal"]) != bool(r["refusal"]):
            print(f"  {i} {l['type']:15} " + " -> ".join(
                f"{'correct' if x.get('correct') else x['refusal'] or 'wrong'} "
                f"(evidence {'full' if x.get('all@5') else 'not full'} in top 5)" for x in (l, r)
            ))  # fmt: skip


def results_table(split: str) -> list[str]:
    """A markdown table of every judged config, read from its summary.json."""
    lines = [
        "| Configuration | Correct | vs baseline (won/lost, p) | Faithful claims | Citations right "
        "| Unanswerable refused | Wrongly refused | All evidence found | MRR@10 "
        "| Latency p50 / p95 (s) | USD per 1,000 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    results = {}
    for path in (EXPERIMENTS / "results").glob(f"*/{split}/summary.json"):
        if path.parts[-3] != "search":
            results[path.parts[-3]] = json.loads(path.read_text(encoding="utf-8"))
    if "baseline" not in results:
        return []

    def right(summary: dict) -> dict[str, bool]:
        return {i: q["correct"] for i, q in summary["per_question"].items() if "correct" in q}

    def count(r: dict) -> str:
        return f"{round(r['value'] * r['n'])}/{r['n']}"

    base = right(results["baseline"])
    for name, s in sorted(results.items(), key=lambda x: (x[0] != "baseline", x[0])):
        config = yaml.safe_load((EXPERIMENTS / "configs" / f"{name}.yaml").read_text("utf-8"))
        mine, g, r = right(s), s["generation"], s["refusals"]
        won, lost, p = mcnemar([mine[i] for i in base], list(base.values()))
        versus = "" if name == "baseline" else f"+{won} / -{lost}, p = {p:.2f}"
        lines.append("| " + " | ".join([
            name, f"{sum(mine.values())}/{len(mine)}", versus,
            f"{g['faithful_claims']['value']:.3f}", f"{g['citation_accuracy']['value']:.3f}",
            count(r["refused_unanswerable"]), count(r["wrongly_refused"]),
            count(s["retrieval"][f"all@{config['top_k']}"]), f"{s['retrieval']['mrr@10']:.3f}",
            f"{s['latency_seconds']['p50']:.1f} / {s['latency_seconds']['p95']:.1f}",
            f"{s['cost']['usd_per_1000_queries']:.3f}",
        ]) + " |")  # fmt: skip
    return lines


DEVIATION_LABELS = {
    "single_prompt": "one prompt (Phase 4 baseline)",
    "strong_prompt": "one prompt, align first + rules",
    "agent_given": "agent, given the procedure",
    "agent_given_recheck": "agent, given the procedure, + re-check",
    "agent": "**agent, end to end (default)**",
    "agent_recheck": "agent, end to end, + re-check",
}


def deviation_table(split: str) -> list[str]:
    """Procedure-deviation checkers on the same cases. A case is exactly right when every flag is
    right and none is missing."""
    from rag.deviation import METHODS, RESULTS, score  # imports LangGraph: only when needed

    cases = {c["id"]: c for c in read_jsonl(EXPERIMENTS.parent / "data/eval/deviations.jsonl")}

    def exact(method: str) -> dict[str, bool]:
        out = {}
        for r in read_jsonl(RESULTS / method / split / "cases.jsonl"):
            c = cases[r["id"]]
            if c["procedure"]:
                s = score([(r["found"], c["expected"], r["procedure"] == c["procedure"])])["all"]
                out[r["id"]] = s["fp"] == s["fn"] == 0
        return out

    def pr(x: dict) -> str:
        return " / ".join("-" if x[k] is None else f"{x[k]:.2f}" for k in ("precision", "recall"))

    done = [m for m in METHODS if (RESULTS / m / split / "summary.json").exists()]
    if "single_prompt" not in done:
        return []
    base = exact("single_prompt")
    lines = [
        "| Checker | Exactly right | vs one prompt (won/lost, p) | All flags P / R | Skipped P / R "
        "| Merged P / R | Reordered P / R | False alarms on clean cases | Procedure found "
        "| LLM calls | Latency p50 / p95 (s) | USD per 1,000 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in done:
        s = json.loads((RESULTS / m / split / "summary.json").read_text(encoding="utf-8"))
        mine, sc = exact(m), s["scores"]
        won, lost, p = mcnemar([mine[i] for i in base], list(base.values()))
        versus = "" if m == "single_prompt" else f"+{won} / -{lost}, p = {p:.2g}"
        found = s["procedure_found"] if m in ("agent", "agent_recheck") else "given"
        if s.get("said_no_procedure"):
            found += f"; said none {s['said_no_procedure']}"
        lines.append("| " + " | ".join([
            DEVIATION_LABELS.get(m, m), f"{sum(mine.values())}/{len(mine)}", versus,
            pr(sc["all"]), pr(sc["skipped"]), pr(sc["merged"]), pr(sc["reordered"]),
            s["false_alarms_on_clean_cases"], found, f"{s['llm_calls_mean']:.1f}",
            f"{s['latency_seconds']['p50']:.1f} / {s['latency_seconds']['p95']:.1f}",
            f"{s['cost']['usd_per_1000_checks']:.3f}",
        ]) + " |")  # fmt: skip
    return lines


TABLE = EXPERIMENTS / "results" / "table.md"


def table_text() -> str:
    """The whole results page, rebuilt from the saved summaries (no model is run)."""
    text = [
        "# Results", "",
        "Built from the saved runs by `uv run python -m rag.compare table`. Don't edit by hand.", "",
        "- *All evidence found* counts questions whose full evidence was in the chunks given to the LLM.",
        "- *p* is the exact McNemar test on the questions that only one of the two gets right.",
        "- Latency is from one laptop; Groq's is the request only, without waiting for the rate limit.",
        "- Cost is what the tokens would cost on Groq's paid plan. Local models are priced as "
        "gpt-oss-20b. Actual spend: $0.",
    ]  # fmt: skip
    for split, title in (("test", "Test questions: the final numbers"),
                         ("dev", "Dev questions: used to choose the setup, so the best one looks "
                                 "a little too good")):  # fmt: skip
        if lines := results_table(split):
            text += ["", f"## {title}", "", *lines]
    text += [
        "", "## Procedure deviations", "",
        "*Exactly right*: every flag right and none missing (cases with a documented procedure). "
        "*P / R*: precision / recall of the flags. Dev (20 cases, drafted) was used to build and "
        "tune the agent; test (24 cases: the 15 from Phase 3 and 9 written by the owner) was run "
        "once. Only the end-to-end agent has to find the procedure itself; dev has 3 cases with no "
        "documented procedure, test has none.",
    ]  # fmt: skip
    for split, title in (("test", "Test cases: the final numbers"), ("dev", "Dev cases")):
        if lines := deviation_table(split):
            text += ["", f"### {title}", "", *lines]
    return "\n".join(text) + "\n"


def write_table() -> None:
    text = table_text()
    TABLE.write_text(text, encoding="utf-8")
    print(text, end="")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    search = sub.add_parser("search")
    search.add_argument("--show", action="store_true", help="only print the saved results")
    answers = sub.add_parser("answers")
    answers.add_argument("a")
    answers.add_argument("b")
    answers.add_argument("--split", choices=["dev", "test"], default="dev")
    sub.add_parser("table")
    args = ap.parse_args()
    if args.what == "table":
        write_table()
        return
    if args.what == "answers":
        compare_answers(args.a, args.b, args.split)
        return
    if not args.show:
        run_search()
    table = summarize_search()
    (OUT / "summary.json").write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
    show_search(table)


if __name__ == "__main__":
    main()

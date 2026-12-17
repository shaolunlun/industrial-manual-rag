"""Evaluation: run one configuration on the question set, judge the answers, write the numbers.

    uv run python -m rag.evaluate baseline                    # dev questions, all steps
    uv run python -m rag.evaluate baseline --steps report     # recompute the metrics only
    uv run python -m rag.evaluate baseline --split test --final

Steps: generate (all answers), then judge (all verdicts), then report. Generation comes first as a
whole because the two models can't share the GPU. Both steps save after every question and pick up
where they stopped.

Everything goes to experiments/results/<config>/<split>/ and is committed, so the results table
can be reproduced. Sources are stored as chunk ids and page numbers, never as text: some manuals
are copyrighted.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

from rag.chunk import Chunk
from rag.generate import Answer, answer, make_sources
from rag.ingest import ROOT
from rag.judge import judge, split_claims
from rag.llm import LLM, LLMConfig
from rag.retrieve import DenseRetriever, Hit, make_retriever

EVAL = ROOT / "data" / "eval"
EXPERIMENTS = ROOT / "experiments"
KS = (1, 3, 5, 10)

_SAME = str.maketrans({"“": '"', "”": '"', "’": "'", "‘": "'", "–": "-", "—": "-"})


def norm(text: str) -> str:
    """Ignore differences in quotes, dashes, spacing and case."""
    return " ".join(text.translate(_SAME).split()).lower()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def append_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def load_questions(split: str) -> list[dict]:
    ids = set(json.loads((EVAL / "splits.json").read_text(encoding="utf-8"))[split])
    questions = [q for q in read_jsonl(EVAL / "questions.jsonl") if q["id"] in ids]
    if len(questions) != len(ids) or any(q["status"] != "approved" for q in questions):
        raise ValueError("splits.json doesn't match the approved questions")
    return questions


# ---------------------------------------------------------------- retrieval metrics


def parts_found(chunk: Chunk, evidence: list[dict], strict: bool) -> set[int]:
    """Which parts of the evidence this chunk delivers.

    strict: the chunk contains the quoted passage. Otherwise it only has to touch the right page,
    which also counts a chunk from the wrong half of that page.
    """
    return {
        e["part"]
        for e in evidence
        if e["doc_id"] == chunk.doc_id
        and e["page"] in chunk.pages
        and (not strict or norm(e["quote"]) in norm(chunk.text))
    }


def retrieval_scores(chunks: list[Chunk], evidence: list[dict]) -> dict[str, float]:
    """Scores for one question; `chunks` are the results, best first.

    hit@k   at least one part of the evidence is in the top k
    all@k   every part is in the top k: what a complete answer needs
    rr      1 / rank of the first chunk with any evidence, 0 if it isn't in the list (MRR = mean)
    page@k  like hit@k, but the right page is enough
    """
    needed = {e["part"] for e in evidence}
    strict = [parts_found(c, evidence, True) for c in chunks]
    loose = [parts_found(c, evidence, False) for c in chunks]
    scores: dict[str, float] = {}
    for k in KS:
        scores[f"hit@{k}"] = float(any(strict[:k]))
        scores[f"all@{k}"] = float(set().union(*strict[:k]) == needed)
        scores[f"page@{k}"] = float(any(loose[:k]))
    scores["rr"] = next((1 / rank for rank, found in enumerate(strict, 1) if found), 0.0)
    return scores


# ---------------------------------------------------------------- step 1: generate


def answer_row(q: dict, a: Answer, top: list[Hit]) -> dict:
    c = a.completion
    return {
        "id": q["id"],
        "text": a.text if not a.refusal else "",
        "refusal": a.refusal,
        "withheld": c.text if a.refusal == "uncited" else "",
        "citations": [{"n": s.number, "doc_id": s.doc_id, "page": s.page} for s in a.citations],
        "invalid_citations": a.invalid_citations,
        "hits": [{"chunk_id": h.chunk.id, "score": round(h.score, 4)} for h in a.hits],
        "retrieved": [h.chunk.id for h in top],  # top 10, for the retrieval metrics
        "retrieval_seconds": round(a.retrieval_seconds, 3),
        "llm_seconds": round(c.seconds, 2) if c else 0.0,
        "prompt_tokens": c.prompt_tokens if c else 0,
        "output_tokens": c.output_tokens if c else 0,
        "cut_off": bool(c and c.finish_reason == "length"),
    }


def generator(config: dict) -> LLMConfig:
    return LLMConfig.from_env(config["llm"], config.get("model"))


def generate(config: dict, questions: list[dict], out: Path) -> None:
    done = {r["id"] for r in read_jsonl(out)}
    todo = [q for q in questions if q["id"] not in done]
    if not todo:
        return
    retriever, llm = make_retriever(config), LLM(generator(config))
    gate = DenseRetriever()  # the same "is this on topic?" check for every configuration
    for r in (retriever, gate):
        r.search("warm up", 1)
    if not llm.config.hosted:
        llm.chat("Reply with OK.", "Ready?", max_tokens=5)  # loading the model isn't query latency
    for i, q in enumerate(todo, 1):
        a = answer(q["question"], retriever, llm, config["top_k"], config["min_score"], gate,
                   config.get("prompt", "baseline"))  # fmt: skip
        append_jsonl(out, [answer_row(q, a, retriever.search(q["question"], max(KS)))])
        print(f"  answered {i}/{len(todo)} {q['id']} {a.refusal or 'ok'}", flush=True)


# ---------------------------------------------------------------- step 2: judge


def judge_answer(llm: LLM, q: dict, row: dict, chunks: dict[str, Chunk]) -> list[dict]:
    """All verdicts for one answer. Refusals are not judged: code can score them."""
    verdicts = []

    def ask(check: str, rubric: str, item: str, **parts: str) -> bool | None:
        try:
            ok, reason = judge(llm, rubric, **parts)
        except json.JSONDecodeError:  # ran into max_tokens; counted in the report
            ok, reason = None, "judge output was not valid JSON"
        verdicts.append({"id": q["id"], "check": check, "item": item, "ok": ok, "reason": reason})
        return ok

    hits = [Hit(chunks[h["chunk_id"]], h["score"]) for h in row["hits"]]
    sources = {s.number: s.text for s in make_sources(hits)}
    for claim in split_claims(row["text"]):
        about = {"full_line": claim.line} if claim.line else {}
        cited = [n for n in claim.cited if n in sources]
        ok = False
        if cited:
            text = "\n\n".join(sources[n] for n in cited)
            ok = ask("cited", "support", claim.text, source_text=text, **about, claim=claim.text,
                question_asked=q["question"])
            verdicts[-1]["sources"] = cited
        else:
            verdicts.append({"id": q["id"], "check": "cited", "item": claim.text, "ok": False,
                             "reason": "no citation", "sources": []})  # fmt: skip
        if ok:  # the cited source supports it, so the retrieved sources do too
            verdicts.append({"id": q["id"], "check": "faithful", "item": claim.text, "ok": True,
                             "reason": "supported by its citation"})  # fmt: skip
        else:
            text = "\n\n".join(sources.values())
            ask("faithful", "support", claim.text, source_text=text, **about, claim=claim.text,
                question_asked=q["question"])

    answer_text = "\n".join(c.text for c in split_claims(row["text"])) or row["text"]
    for point in q["key_points"]:
        ask("key_point", "key_point", point,
            question=q["question"], answer=answer_text, required_fact=point)  # fmt: skip
    if q["type"] != "unanswerable":
        ask("consistent", "consistency", "",
            question=q["question"], reference_answer=q["answer"], answer=answer_text)  # fmt: skip
    return verdicts


def judge_all(config: dict, questions: list[dict], answers: Path, out: Path) -> None:
    rows = {r["id"]: r for r in read_jsonl(answers)}
    done = {v["id"] for v in read_jsonl(out)}
    todo = [q for q in questions if not rows[q["id"]]["refusal"] and q["id"] not in done]
    if not todo:
        return
    llm = LLM(LLMConfig.from_env("JUDGE"))
    chunks = {c.id: c for c in make_retriever(config).chunks}
    for i, q in enumerate(todo, 1):
        verdicts = judge_answer(llm, q, rows[q["id"]], chunks)
        append_jsonl(out, verdicts)
        print(f"  judged {i}/{len(todo)} {q['id']} ({len(verdicts)} verdicts)", flush=True)


# ---------------------------------------------------------------- step 3: report


def rate(values: list[bool | float]) -> dict:
    """A share with its sample size and 95% Wilson interval, so small samples look small."""
    n = len(values)
    if n == 0:
        return {"value": None, "n": 0}
    p, z = sum(values) / n, 1.96
    centre, spread = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    low, high = (centre - spread) / (1 + z * z / n), (centre + spread) / (1 + z * z / n)
    return {"value": round(p, 3), "n": n, "ci95": [round(low, 3), round(high, 3)]}


def mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def percentile(values: list[float], p: float) -> float | None:
    """Nearest-rank percentile: always a value that was really measured."""
    ranked = sorted(values)
    return ranked[max(0, math.ceil(p / 100 * len(ranked)) - 1)] if ranked else None


def summarize(
    questions: list[dict], rows: list[dict], verdicts: list[dict], chunks: dict[str, Chunk],
    prices: dict,
) -> dict:  # fmt: skip
    by_id = {r["id"]: r for r in rows}
    answerable = [q for q in questions if q["type"] != "unanswerable"]
    unanswerable = [q for q in questions if q["type"] == "unanswerable"]
    answered = [q for q in answerable if not by_id[q["id"]]["refusal"]]

    retrieval = [
        retrieval_scores([chunks[i] for i in by_id[q["id"]]["retrieved"]], q["evidence"])
        for q in answerable
    ]
    grouped: dict[tuple[str, str], list[bool]] = {}
    for v in verdicts:
        if v["ok"] is not None:
            grouped.setdefault((v["id"], v["check"]), []).append(v["ok"])

    def flat(check: str) -> list[bool]:
        return [ok for q in answerable for ok in grouped.get((q["id"], check), [])]

    completeness, correct = {}, {}
    for q in answerable:  # a wrongly refused question scores 0, or refusing would look good
        points = grouped.get((q["id"], "key_point"), [])
        completeness[q["id"]] = sum(points) / len(points) if points else 0.0
        correct[q["id"]] = bool(points) and all(points) and all(grouped[q["id"], "consistent"])

    def cites_gold(q: dict) -> bool:
        gold = {(e["doc_id"], e["page"]) for e in q["evidence"]}
        return any((c["doc_id"], c["page"]) in gold for c in by_id[q["id"]]["citations"])

    called = [r for r in rows if r["prompt_tokens"]]
    seconds = [r["retrieval_seconds"] + r["llm_seconds"] for r in called]
    tokens_in = mean([r["prompt_tokens"] for r in rows])
    tokens_out = mean([r["output_tokens"] for r in rows])
    price = prices["models"][prices["reference"]]
    return {
        "questions": {"answerable": len(answerable), "unanswerable": len(unanswerable)},
        "retrieval": {
            **{key: rate([s[key] for s in retrieval]) for key in retrieval[0] if key != "rr"},
            "mrr@10": mean([s["rr"] for s in retrieval]),
        },
        "generation": {
            "correct": rate(list(correct.values())),
            "completeness": mean(list(completeness.values())),
            "consistent": rate(flat("consistent")),
            "faithful_claims": rate(flat("faithful")),
            "fully_faithful_answers": rate(
                [all(grouped.get((q["id"], "faithful"), [])) for q in answered]
            ),
            "citation_accuracy": rate(flat("cited")),
            "cites_gold_page": rate([cites_gold(q) for q in answered]),
        },
        "refusals": {
            "refused_unanswerable": rate([bool(by_id[q["id"]]["refusal"]) for q in unanswerable]),
            "wrongly_refused": rate([bool(by_id[q["id"]]["refusal"]) for q in answerable]),
        },
        "latency_seconds": {"p50": percentile(seconds, 50), "p95": percentile(seconds, 95)},
        "cost": {
            "prompt_tokens_mean": tokens_in,
            "output_tokens_mean": tokens_out,
            "usd_per_1000_queries": round(
                (tokens_in * price["input"] + tokens_out * price["output"]) / 1000, 3
            ),
            "priced_as": prices["reference"],
            "actual_spend_usd": 0,
        },
        "judge_failures": sum(v["ok"] is None for v in verdicts),
        "cut_off_answers": sum(r["cut_off"] for r in rows),
        "per_question": {
            q["id"]: {
                "type": q["type"], "author": q["author"], "refusal": by_id[q["id"]]["refusal"],
                **({"hit@5": s["hit@5"], "all@5": s["all@5"], "correct": correct[q["id"]],
                    "completeness": round(completeness[q["id"]], 2)} if s else {}),
            }
            for q, s in [*zip(answerable, retrieval, strict=True), *((q, None) for q in unanswerable)]
        },
    }  # fmt: skip


def show(summary: dict) -> None:
    for block in ("retrieval", "generation", "refusals"):
        print(f"\n{block}")
        for key, v in summary[block].items():
            if isinstance(v, dict) and v["n"]:
                print(f"  {key:24} {v['value']:.3f}  (n={v['n']}, 95% CI {v['ci95'][0]:.2f}-{v['ci95'][1]:.2f})")  # fmt: skip
            else:
                print(f"  {key:24} {v if not isinstance(v, dict) else 'no cases'}")
    print("\nlatency", summary["latency_seconds"], "\ncost", summary["cost"])
    print("judge failures", summary["judge_failures"], "| cut off", summary["cut_off_answers"])


# ---------------------------------------------------------------- command line


def start_run(folder: Path, config: dict) -> None:
    """Record what produced the results, and refuse to mix two configurations in one folder."""
    path = folder / "run.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8"))["config"] != config:
            raise SystemExit(f"{folder} holds results of another configuration: rename the config")
        return
    folder.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()  # fmt: skip
    info = {
        "config": config,
        "llm": generator(config).model,
        "judge": LLMConfig.from_env("JUDGE").model,
        "started": datetime.now().isoformat(timespec="seconds"),
        "git_commit": commit,
    }
    path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("config", help="name of a file in experiments/configs, without .yaml")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--final", action="store_true", help="needed to touch the test questions")
    ap.add_argument("--steps", default="generate,judge,report")
    args = ap.parse_args()
    if args.split == "test" and not args.final:
        ap.error("the test split is for final numbers only; add --final if this is the final run")

    config_path = EXPERIMENTS / "configs" / f"{args.config}.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    folder = EXPERIMENTS / "results" / config["name"] / args.split
    start_run(folder, config)
    questions = load_questions(args.split)
    answers, verdicts = folder / "answers.jsonl", folder / "judgements.jsonl"
    steps = args.steps.split(",")
    if "generate" in steps:
        generate(config, questions, answers)
    if "judge" in steps:
        judge_all(config, questions, answers, verdicts)
    if "report" in steps:
        prices = yaml.safe_load((EXPERIMENTS / "prices.yaml").read_text(encoding="utf-8"))
        if (model := generator(config).model) in prices["models"]:
            prices["reference"] = model  # a hosted model has its own price
        chunks = {c.id: c for c in make_retriever(config).chunks}
        summary = summarize(questions, read_jsonl(answers), read_jsonl(verdicts), chunks, prices)
        (folder / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        show(summary)


if __name__ == "__main__":
    main()

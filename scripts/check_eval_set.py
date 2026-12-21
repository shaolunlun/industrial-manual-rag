"""Check the evaluation set against the parsed manuals. Run it after every edit.

    uv run python scripts/check_eval_set.py

It can prove that a quote is on its page, that an "absent" term is nowhere in the corpus and that
the files are consistent. It can't prove that an answer is right: that is what the review is for.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter

from rag.ingest import ROOT, load_pages

EVAL = ROOT / "data" / "eval"
TYPES = {"fact", "procedure", "list", "multi_part", "troubleshooting", "unanswerable"}
DEVIATIONS = {"skipped", "merged", "reordered"}
STATUSES = {"draft", "approved", "rejected"}
AUTHORS = {"claude", "owner"}
SPLITS = {"dev", "test"}  # deviation cases; the questions' split is in splits.json

_SAME = str.maketrans({"“": '"', "”": '"', "’": "'", "‘": "'", "–": "-", "—": "-"})


def norm(text: str) -> str:
    """Ignore differences in quotes, dashes, spacing and case."""
    return re.sub(r"\s+", " ", text.translate(_SAME)).strip().lower()


def load(name: str) -> list[dict]:
    with (EVAL / f"{name}.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def check_questions(questions: list[dict], pages: dict[tuple[str, int], str]) -> list[str]:
    problems = []
    for q in questions:

        def bad(message: str, qid: str = q["id"]) -> None:
            problems.append(f"{qid}: {message}")

        if q["type"] not in TYPES or q["status"] not in STATUSES or q["author"] not in AUTHORS:
            bad("unknown type, status or author")
        if q["type"] == "unanswerable":
            if q["answer"] or q["evidence"] or q["key_points"]:
                bad("unanswerable, but has an answer, key points or evidence")
            for term in q.get("absent", []):
                found = [k for k, text in pages.items() if re.search(term, text, re.I)]
                if found:
                    bad(f"{term!r} should be absent, but is on {found[:3]}")
            continue
        if not (q["answer"] and q["key_points"] and q["evidence"]):
            bad("needs an answer, key points and evidence")
        for e in q["evidence"]:
            text = pages.get((e["doc_id"], e["page"]))
            if text is None:
                bad(f"no page {e['doc_id']} p{e['page']}")
            elif norm(e["quote"]) not in norm(text):
                bad(f"quote not on {e['doc_id']} p{e['page']}: {e['quote']!r}")
    repeated = [k for k, n in Counter(norm(q["question"]) for q in questions).items() if n > 1]
    return problems + [f"duplicate question: {k}" for k in repeated]


def check_deviations(
    cases: list[dict], procedures: list[dict], pages: dict[tuple[str, int], str]
) -> list[str]:
    problems = []
    by_id = {p["id"]: p for p in procedures}
    for p in procedures:
        for s in p["steps"]:
            if norm(s["text"]) not in norm(pages.get((p["doc_id"], s["page"]), "")):
                problems.append(f"{p['id']}: step {s['n']} not on p{s['page']}: {s['text']!r}")
    for c in cases:
        if c.get("expected_author", c.get("author", "claude")) not in AUTHORS:
            problems.append(f"{c['id']}: unknown expected_author")
        if c.get("split") not in SPLITS:
            problems.append(f"{c['id']}: split must be one of {sorted(SPLITS)}")
        if c["procedure"] is None:  # no documented procedure: the checker should say so
            if c["expected"]:
                problems.append(f"{c['id']}: no procedure, so nothing can be expected")
            continue
        p = by_id.get(c["procedure"])
        if p is None:
            problems.append(f"{c['id']}: unknown procedure {c['procedure']}")
            continue
        valid = {s["n"] for s in p["steps"]}
        for e in c["expected"]:
            if e["type"] not in DEVIATIONS or not e["steps"] or not set(e["steps"]) <= valid:
                problems.append(f"{c['id']}: bad expected deviation {e}")
            if e["type"] == "merged" and len(e["steps"]) < 2:
                problems.append(f"{c['id']}: merged needs at least two steps")
            if e["type"] == "reordered" and not p["ordered"]:
                problems.append(f"{c['id']}: reordered, but the procedure has no fixed order")
    return problems


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pages = {(p.doc_id, p.page): "\n".join(b.text for b in p.blocks) for p in load_pages()}
    questions, procedures, cases = load("questions"), load("procedures"), load("deviations")
    problems = check_questions(questions, pages) + check_deviations(cases, procedures, pages)

    print(f"{len(questions)} questions: {dict(Counter(q['type'] for q in questions))}")
    print(f"  status {dict(Counter(q['status'] for q in questions))}, "
          f"author {dict(Counter(q['author'] for q in questions))}")  # fmt: skip
    docs = Counter(d for q in questions for d in {e["doc_id"] for e in q["evidence"]})
    print(f"  questions per document: {dict(docs)}")
    print(f"{len(cases)} deviation cases: "
          f"{dict(Counter(e['type'] for c in cases for e in c['expected']))}, "
          f"{sum(not c['expected'] for c in cases)} without any deviation "
          f"({sum(c['procedure'] is None for c in cases)} with no documented procedure), "
          f"status {dict(Counter(c['status'] for c in cases))}, "
          f"split {dict(Counter(c['split'] for c in cases))}")  # fmt: skip
    for p in problems:
        print(f"[PROBLEM] {p}")
    print("OK: no problems" if not problems else f"{len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())

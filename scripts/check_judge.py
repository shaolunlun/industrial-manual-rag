"""Test the judge on cases where the right verdict is known, before trusting it on real answers.

    uv run python scripts/check_judge.py                 # everything, about 25 minutes
    uv run python scripts/check_judge.py consistency     # one rubric

Built from the dev questions only, without using any RAG output:
  key_point    reference answer vs its own key points (should be present) and vs the key points of
               a question about something else (should be missing)
  support      reference answer vs its own gold pages (should be supported), vs the gold pages of
               another question and with one number changed (should not)
  consistency  reference answer with one number changed (should contradict), and the key points
               written as an answer, and the reference answer followed by unrelated extra
               information (should be consistent)

Earlier versions of the judge are kept to show what each change did:
  v1  excused wrong values ("7 hours" for "2 hours") as small differences. Three of its misses were
      bad test cases, where the changed number was only a list number. Those are skipped now.
  v2  stricter on values. Passed these tests, but on real answers it called extra information a
      contradiction and supported claims with quotes that weren't in the source. So now the judge
      must show its evidence, and the tests include extra information and changed numbers.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict

from rag.evaluate import EXPERIMENTS, load_questions
from rag.ingest import load_pages
from rag.judge import judge
from rag.llm import LLM, LLMConfig


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    pages = {(p.doc_id, p.page): "\n".join(b.text for b in p.blocks) for p in load_pages()}
    questions = [q for q in load_questions("dev") if q["type"] != "unanswerable"]
    llm, results = LLM(LLMConfig.from_env("JUDGE")), []
    only = sys.argv[1] if len(sys.argv) > 1 else ""  # one rubric, to retest after changing it

    def ask(check: str, rubric: str, expected: bool, qid: str, **parts: str) -> None:
        if only and rubric != only:
            return
        ok, reason = judge(llm, rubric, **parts)
        results.append({"check": check, "id": qid, "expected": expected, "verdict": ok,
                        "item": parts.get("required_fact") or parts.get("answer") or parts["claim"],
                        "reason": reason})  # fmt: skip

    def gold_text(q: dict) -> str:
        return "\n\n".join(pages[k] for k in dict.fromkeys((e["doc_id"], e["page"]) for e in q["evidence"]))

    for i, q in enumerate(questions):
        # Halfway round the list: another topic, in most cases another document.
        other = questions[(i + len(questions) // 2) % len(questions)]
        for point in q["key_points"]:
            ask("key_point, own answer", "key_point", True, q["id"],
                question=q["question"], answer=q["answer"], required_fact=point)  # fmt: skip
        ask("key_point, other answer", "key_point", False, q["id"],
            question=q["question"], answer=other["answer"], required_fact=q["key_points"][0])  # fmt: skip
        claim = {"claim": q["answer"], "question_asked": q["question"]}
        ask("support, own pages", "support", True, q["id"], source_text=gold_text(q), **claim)
        ask("support, other pages", "support", False, q["id"], source_text=gold_text(other), **claim)
        about = {"question": q["question"], "reference_answer": q["answer"]}
        ask("consistency, key points as answer", "consistency", True, q["id"],
            **about, answer="; ".join(q["key_points"]))  # fmt: skip
        ask("consistency, extra information", "consistency", True, q["id"],
            **about, answer=q["answer"] + " Also: " + other["answer"])  # fmt: skip
        # A number that isn't a list number ("2. ") or part of a code like P00.02.
        number = re.search(r"(?<![\w.])\d+(?![\w.]*\d)(?!\. )", q["answer"])
        if number:
            wrong = q["answer"][: number.start()] + str(int(number[0]) * 3 + 1) + q["answer"][number.end() :]
            ask("consistency, changed number", "consistency", False, q["id"],
                **about, answer=wrong)  # fmt: skip
            ask("support, changed number", "support", False, q["id"],
                source_text=gold_text(q), claim=wrong, question_asked=q["question"])  # fmt: skip
        print(f"{i + 1}/{len(questions)}", end=" ", flush=True)

    groups = defaultdict(list)
    for r in results:
        groups[r["check"]].append(r["expected"] == r["verdict"])
    scores = {k: f"{sum(v)} of {len(v)}" for k, v in groups.items()}
    print("\n" + json.dumps(scores, indent=1))
    for r in results:
        if r["expected"] != r["verdict"]:
            print(f"\nWRONG {r['check']} {r['id']}\n  item: {r['item'][:300]}\n  judge: {r['reason'][:300]}")
    out = EXPERIMENTS / "results" / "judge_check.json"
    if only:  # keep the other rubrics' results
        old = json.loads(out.read_text(encoding="utf-8"))
        results = [r for r in old["cases"] if not r["check"].startswith(only)] + results
        scores = {k: v for k, v in old["right"].items() if not k.startswith(only)} | scores
    out.write_text(json.dumps({"judge": llm.config.model, "right": scores, "cases": results},
                              indent=1, ensure_ascii=False) + "\n", encoding="utf-8")  # fmt: skip


if __name__ == "__main__":
    main()

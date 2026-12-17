"""Split the approved questions into dev and test. Run once; the result is committed.

    uv run python scripts/make_split.py

dev   choose configurations, read failures, adjust prompts
test  final numbers only, run once for the baseline and once for the chosen configuration

Without this, the best of many configurations would be picked and reported on the same questions,
and its score would look better than it is. The split is half and half within each question type and
author. Two exceptions to pure chance:
- questions already tried in Phase 2 go to dev, because their failures have been seen;
- questions with the same answer stay together, so that dev doesn't give a test question away.
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter

from check_eval_set import EVAL, load

SEED = 42
OUT = EVAL / "splits.json"
SEEN = {"q003", "q013", "q018", "q057", "q058"}  # tried by hand in Phase 2
SAME_ANSWER = [("q001", "q083")]


def make_split(questions: list[dict], seed: int = SEED) -> dict[str, list[str]]:
    approved = [q for q in questions if q["status"] == "approved"]
    strata: dict[tuple[str, str], list[str]] = {}
    for q in approved:
        strata.setdefault((q["author"], q["type"]), []).append(q["id"])
    follows = {b: a for a, b in SAME_ANSWER}
    rng, side = random.Random(seed), {}
    dev_total = test_total = 0
    for key in sorted(strata):
        ids = sorted(strata[key])
        rng.shuffle(ids)
        ids.sort(key=lambda i: i not in SEEN)  # seen questions first: they fill the dev half
        half = len(ids) // 2
        if len(ids) % 2 and dev_total <= test_total:  # odd groups: top up the smaller side
            half += 1
        for n, qid in enumerate(ids):
            side[qid] = "dev" if n < half or qid in SEEN else "test"
        dev_total, test_total = (list(side.values()).count(s) for s in ("dev", "test"))
    for b, a in follows.items():
        side[b] = side[a]
    return {s: sorted(i for i, v in side.items() if v == s) for s in ("dev", "test")}


def main() -> int:
    if OUT.exists():
        print(f"{OUT.name} exists. Changing it after seeing results would defeat its purpose.")
        return 1
    questions = load("questions")
    split = make_split(questions)
    OUT.write_text(json.dumps({"seed": SEED, **split}, indent=1) + "\n", encoding="utf-8")
    by_id = {q["id"]: q for q in questions}
    for s in ("dev", "test"):
        qs = [by_id[i] for i in split[s]]
        print(s, len(qs), dict(Counter(q["type"] for q in qs)), dict(Counter(q["author"] for q in qs)),
              "documents", len({e["doc_id"] for q in qs for e in q["evidence"]}))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())

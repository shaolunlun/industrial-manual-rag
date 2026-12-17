"""Procedure deviations: scoring, and the simplest checker that could work (one prompt).

    uv run python -m rag.deviation

The single prompt is the baseline that the Phase 6 agent has to beat. It is given the documented
procedure, so it only measures the comparison, not whether the right procedure is found.
"""

from __future__ import annotations

import json
import sys

from rag.evaluate import EVAL, EXPERIMENTS, read_jsonl
from rag.llm import LLM

TYPES = ("skipped", "merged", "reordered")

PROMPT = """You compare what a technician did with a documented procedure and list the deviations.

skipped: a documented step was not done at all.
merged: two or more documented steps were done as one action. List all the merged steps.
reordered: a documented step was done at the wrong point in the sequence. List the step that moved.

Rules:
- The technician uses other words than the document. Match actions by meaning.
- Extra actions that are not in the procedure are not deviations.
- If the procedure is marked "any order", nothing can be reordered.
- If everything was done, in order and separately, return an empty list.
- "steps" are the numbers of the documented steps, not of the technician's actions.

First write a short comparison, then the deviations."""

SCHEMA = {
    "type": "object",
    "properties": {
        "comparison": {"type": "string"},
        "deviations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"enum": list(TYPES)},
                    "steps": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["type", "steps"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["comparison", "deviations"],
    "additionalProperties": False,
}


def single_skips(flags: list[dict]) -> list[dict]:
    """'skipped 2 and 5' and 'skipped 2' + 'skipped 5' mean the same, so always use the second."""
    out = []
    for f in flags:
        groups = [[s] for s in f["steps"]] if f["type"] == "skipped" else [f["steps"]]
        for steps in groups:
            flag = {"type": f["type"], "steps": sorted(set(steps))}
            if flag not in out:
                out.append(flag)
    return out


def matches(found: dict, expected: dict) -> bool:
    """Same type and same steps. For a reorder, naming one of the expected steps is enough:
    when two neighbours swap places, either of them could be the one that moved."""
    if found["type"] != expected["type"] or not found["steps"]:
        return False
    if found["type"] == "reordered":
        return set(found["steps"]) <= set(expected["steps"])
    return found["steps"] == expected["steps"]


def score(cases: list[tuple[list[dict], list[dict]]]) -> dict:
    """[(found, expected)] -> precision and recall per type. Each expected flag counts once."""
    count = {t: {"tp": 0, "fp": 0, "fn": 0} for t in TYPES}
    for found, expected in cases:
        left, used = single_skips(expected), []
        for f in single_skips(found):
            if any(matches(f, e) for e in used):  # both halves of one swap, reported separately
                continue
            hit = next((e for e in left if matches(f, e)), None)
            count[f["type"]]["tp" if hit else "fp"] += 1
            if hit:
                left.remove(hit)
                used.append(hit)
        for e in left:
            count[e["type"]]["fn"] += 1
    count["all"] = {k: sum(count[t][k] for t in TYPES) for k in ("tp", "fp", "fn")}
    for c in count.values():
        c["precision"] = round(c["tp"] / (c["tp"] + c["fp"]), 3) if c["tp"] + c["fp"] else None
        c["recall"] = round(c["tp"] / (c["tp"] + c["fn"]), 3) if c["tp"] + c["fn"] else None
    return count


def check_with_one_prompt(llm: LLM, procedure: dict, described: list[str]) -> dict:
    order = "in this order" if procedure["ordered"] else "any order"
    steps = "\n".join(f"{s['n']}. {s['text']}" for s in procedure["steps"])
    actions = "\n".join(f"- {d}" for d in described)
    user = f"DOCUMENTED PROCEDURE ({order}):\n{steps}\n\nWHAT THE TECHNICIAN DID, IN TIME ORDER:\n{actions}"
    return json.loads(llm.chat(PROMPT, user, max_tokens=800, schema=SCHEMA).text)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    cases = [c for c in read_jsonl(EVAL / "deviations.jsonl") if c["status"] == "approved"]
    procedures = {p["id"]: p for p in read_jsonl(EVAL / "procedures.jsonl")}
    llm, rows = LLM(), []
    for c in cases:
        result = check_with_one_prompt(llm, procedures[c["procedure"]], c["described"])
        rows.append({"id": c["id"], "found": result["deviations"], "expected": c["expected"],
                     "comparison": result["comparison"]})  # fmt: skip
        print(c["id"], "found", result["deviations"], "| expected", c["expected"], flush=True)
    scores = score([(r["found"], r["expected"]) for r in rows])
    clean = [r for r in rows if not r["expected"]]
    scores["false_alarms_on_clean_cases"] = f"{sum(bool(r['found']) for r in clean)} of {len(clean)}"
    folder = EXPERIMENTS / "results" / "deviation_single_prompt"
    folder.mkdir(parents=True, exist_ok=True)
    out = {"model": llm.config.model, "scores": scores, "cases": rows}
    (folder / "results.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for name, s in scores.items():
        print(name, s)


if __name__ == "__main__":
    main()

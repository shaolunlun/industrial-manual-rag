"""Procedure deviations: scoring, two one-prompt baselines, and the harness that compares them
with the agent (rag.agent).

    uv run python -m rag.deviation <method> [--split dev|test]       (dev is the default)

Methods:
  single_prompt   one naive prompt (the Phase 4 baseline)
  strong_prompt   one prompt that aligns first and states the rules; the LLM still classifies
  agent_given          the agent, given the documented procedure (align + classify)
  agent_given_recheck  the same with the re-check step
  agent                the agent end to end: it has to find the procedure itself
  agent_recheck        the same with the re-check step

The re-check is off by default: on dev it fixed 2 cases and broke 3.
The first four are given the procedure, so they measure the comparison alone and are scored on the
cases that have one. The end-to-end ones also see the cases whose procedure is not in the library.

Results: experiments/results/deviation/<method>/<split>/ (cases.jsonl + summary.json). It saves
after every case and resumes. The test split is for the final run only, so it needs --final.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

import yaml

from rag.agent import check_procedure
from rag.evaluate import EVAL, EXPERIMENTS, ROOT, append_jsonl, mean, percentile, read_jsonl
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


def score(cases: list[tuple]) -> dict:
    """[(found, expected)] or [(found, expected, right_procedure)] -> precision and recall per type.
    Each expected flag counts once. Flags about the wrong procedure can't be right, even when their
    step numbers happen to match."""
    count = {t: {"tp": 0, "fp": 0, "fn": 0} for t in TYPES}
    for found, expected, *right in cases:
        left, used = single_skips(expected), []
        for f in single_skips(found):
            if right and not right[0]:
                count[f["type"]]["fp"] += 1
                continue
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


def check_with_one_prompt(llm: LLM, procedure: dict, described: list[str], prompt: str = PROMPT,
                          schema: dict = SCHEMA) -> dict:  # fmt: skip
    order = "in this order" if procedure["ordered"] else "any order"
    steps = "\n".join(f"{s['n']}. {s['text']}" for s in procedure["steps"])
    if prompt == PROMPT:  # unchanged since Phase 4
        actions = "\n".join(f"- {d}" for d in described)
    else:  # the strong prompt's alignment refers to actions by number
        actions = "\n".join(f"{i}. {d}" for i, d in enumerate(described, 1))
    user = f"DOCUMENTED PROCEDURE ({order}):\n{steps}\n\nWHAT THE TECHNICIAN DID, IN TIME ORDER:\n{actions}"
    reply = llm.chat(prompt, user, max_tokens=800 + 40 * len(described), schema=schema)
    return json.loads(reply.text) | {"usage": {"llm_calls": 1, "prompt_tokens": reply.prompt_tokens,
                                               "output_tokens": reply.output_tokens}}  # fmt: skip


# The same rules as the agent (align first; deviations follow from the alignment), in one prompt.
# The example is made up, so it doesn't come from any evaluation case.
STRONG_PROMPT = """You compare what a technician did with a documented procedure and list the deviations.

Work in two stages.

1. Alignment. For every action, list the numbers of the documented steps that it performs.
- Match by meaning: the technician uses other words than the document.
- Most actions perform exactly one step. List two or more only if this one action clearly does all of them.
- An extra action that is not in the procedure (such as putting on gloves) gets [].
- Two actions may each do part of the same step.
- Don't use the position of an action to decide which step it performs.

2. Deviations, taken only from the alignment:
- skipped: a documented step that is in no action's list.
- merged: one action whose list has two or more steps. Give those steps.
- reordered (only if the procedure has a required order): write the steps in the order the actions
  perform them. A step that is out of place in that sequence is reordered; the steps that are still
  in order are not. If two neighbouring steps swapped places, name one of them.
Nothing else is a deviation. If every step is performed, separately and in order, the list is empty.

Example (made up). Procedure, in this order: 1. Switch off 2. Open the cover 3. Replace the fuse 4. Close the cover
Actions: 1. Put on gloves 2. Opened the cover 3. Switched off 4. Swapped the fuse and shut the cover
Alignment: 1 -> [], 2 -> [2], 3 -> [1], 4 -> [3, 4]
Deviations: reordered [1] (steps were done as 2, 1, 3, 4), merged [3, 4]. Nothing was skipped."""

STRONG_SCHEMA = {
    "type": "object",
    "properties": {
        "alignment": {"type": "array", "items": {
            "type": "object",
            "properties": {"action": {"type": "integer"},
                           "steps": {"type": "array", "items": {"type": "integer"}}},
            "required": ["action", "steps"], "additionalProperties": False,
        }},
        "deviations": SCHEMA["properties"]["deviations"],
    },
    "required": ["alignment", "deviations"],
    "additionalProperties": False,
}  # fmt: skip

METHODS = (
    "single_prompt", "strong_prompt", "agent_given", "agent_given_recheck", "agent", "agent_recheck"
)  # fmt: skip
END_TO_END = ("agent", "agent_recheck")
RESULTS = EXPERIMENTS / "results" / "deviation"


def run_case(method: str, llm: LLM, case: dict, procedures: dict[str, dict]) -> dict:
    procedure = procedures.get(case["procedure"])
    if method in ("single_prompt", "strong_prompt"):
        prompt, schema = (
            (PROMPT, SCHEMA) if method == "single_prompt" else (STRONG_PROMPT, STRONG_SCHEMA)
        )
        start = time.perf_counter()
        out = check_with_one_prompt(llm, procedure, case["described"], prompt, schema)
        return {"procedure": case["procedure"], "found": out["deviations"],
                "seconds": round(time.perf_counter() - start, 2), **out["usage"],
                "detail": {k: v for k, v in out.items() if k not in ("deviations", "usage")}}  # fmt: skip
    report = check_procedure(
        case["described"], procedure=None if method in END_TO_END else procedure, llm=llm,
        use_recheck=method.endswith("_recheck"),
    )  # fmt: skip
    found = [{"type": d["type"], "steps": d["steps"]} for d in report["deviations"]]
    return {"procedure": (report["procedure"] or {}).get("id"), "found": found,
            "seconds": report["seconds"], "llm_calls": report["llm_calls"],
            "prompt_tokens": report["prompt_tokens"], "output_tokens": report["output_tokens"],
            "detail": {k: report[k] for k in ("shortlist", "first_alignment", "first_flags",
                                              "alignment", "checks")}}  # fmt: skip


def summarize(cases: list[dict], rows: list[dict], prices: dict) -> dict:
    by_id = {r["id"]: r for r in rows}
    with_proc = [c for c in cases if c["procedure"]]
    pairs = []
    for c in with_proc:
        r = by_id[c["id"]]
        # flags about the wrong procedure are all false, and every expected flag is missed
        pairs.append((r["found"], c["expected"], r["procedure"] == c["procedure"]))
    scores = score(pairs)
    clean = [c for c in with_proc if not c["expected"]]
    exact = [
        c
        for c, pair in zip(with_proc, pairs)
        if score([pair])["all"]["fp"] == score([pair])["all"]["fn"] == 0
    ]
    none = [c for c in cases if not c["procedure"]]
    price = prices["models"][prices["reference"]]
    tokens_in = mean([r["prompt_tokens"] for r in rows])
    tokens_out = mean([r["output_tokens"] for r in rows])
    seconds = [r["seconds"] for r in rows]
    return {
        "cases": {"with_procedure": len(with_proc), "without_procedure": len(none)},
        "scores": scores,
        "cases_exactly_right": f"{len(exact)} of {len(with_proc)}",
        "false_alarms_on_clean_cases": f"{sum(bool(by_id[c['id']]['found']) for c in clean)} of {len(clean)}",
        "procedure_found": f"{sum(by_id[c['id']]['procedure'] == c['procedure'] for c in with_proc)} of {len(with_proc)}",
        "said_no_procedure": f"{sum(by_id[c['id']]['procedure'] is None for c in none)} of {len(none)}" if none else None,
        "llm_calls_mean": mean([r["llm_calls"] for r in rows]),
        "latency_seconds": {"p50": percentile(seconds, 50), "p95": percentile(seconds, 95)},
        "cost": {"prompt_tokens_mean": tokens_in, "output_tokens_mean": tokens_out,
                 "usd_per_1000_checks": round((tokens_in * price["input"] + tokens_out * price["output"]) / 1000, 3),
                 "priced_as": prices["reference"], "actual_spend_usd": 0},
    }  # fmt: skip


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--final", action="store_true", help="needed for the test split")
    args = parser.parse_args()
    if args.split == "test" and not args.final:
        sys.exit("The test split is for the one final run: add --final if this is it.")

    cases = [c for c in read_jsonl(EVAL / "deviations.jsonl")
             if c["status"] == "approved" and c["split"] == args.split]  # fmt: skip
    if args.method not in END_TO_END:
        cases = [c for c in cases if c["procedure"]]  # the others are given the procedure
    procedures = {p["id"]: p for p in read_jsonl(EVAL / "procedures.jsonl")}
    llm = LLM()
    folder = RESULTS / args.method / args.split
    folder.mkdir(parents=True, exist_ok=True)
    config = {"method": args.method, "model": llm.config.model, "split": args.split}
    config_path = folder / "config.json"
    if config_path.exists() and json.loads(config_path.read_text())["model"] != config["model"]:
        sys.exit(f"{folder} holds results of another model: use another folder")
    config_path.write_text(json.dumps(config, indent=1) + "\n")

    path = folder / "cases.jsonl"
    done = {r["id"] for r in read_jsonl(path)}
    for c in cases:
        if c["id"] in done:
            continue
        row = {"id": c["id"], **run_case(args.method, llm, c, procedures)}
        append_jsonl(path, [row])
        print(c["id"], row["procedure"], "found", row["found"], "| expected", c["expected"],
              f"| {row['seconds']} s, {row['llm_calls']} calls", flush=True)  # fmt: skip

    rows = [r for r in read_jsonl(path) if r["id"] in {c["id"] for c in cases}]
    prices = yaml.safe_load((EXPERIMENTS / "prices.yaml").read_text(encoding="utf-8"))
    summary = summarize(cases, rows, prices)
    commit = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=ROOT, check=False,
                            capture_output=True, text=True).stdout.strip()  # fmt: skip
    (folder / "summary.json").write_text(
        json.dumps(config | {"git_commit": commit} | summary, indent=1) + "\n",
        encoding="utf-8",
    )
    for k, v in summary.items():
        print(k, v)


if __name__ == "__main__":
    main()

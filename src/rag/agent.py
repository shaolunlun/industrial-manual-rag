"""Procedure-deviation agent: what a technician did -> skipped, merged and reordered steps.

    uv run python -m rag.agent            (a demo on one made-up description)

The graph (LangGraph), in a fixed order:

    find_procedure --(none found)--> END
          |
        align  ->  classify  --(no flags, or already re-checked)-->  END
                     ^   |
                     |   v
                    recheck   (once)

- find_procedure: the documented procedure comes from a small library (data/eval/procedures.jsonl:
  numbered steps with page citations). Embeddings shortlist 3; the LLM picks one or "none".
  An embedding threshold alone can't do this: in Phase 2 near misses scored as high as real matches.
- align (LLM): for each action, which documented step(s) it performs. This is the only judgement
  of meaning, and the one thing an LLM is needed for.
- classify (code): the deviations follow from the alignment by fixed rules, so they are the same
  every time and can be explained step by step. The single-prompt baseline let the LLM decide what
  counts as a merge or a reorder, and it made up 30 flags to find 7.
- recheck (LLM, once): each flag rests on a few alignment decisions; ask about exactly those again,
  one small question each. Then classify again.
  Off by default (use_recheck=True turns it on): on the 17 dev cases it fixed 2 and broke 3. Its
  "where is step X done?" question finds a related action too easily, which turns a correct
  "skipped" into a false "merged".

Why a fixed graph and not an agent that chooses its own tools: the steps are always the same, and
an 8B local model is unreliable at multi-step tool calling. The graph still branches (no procedure
found? re-check turned on and anything flagged?) and can loop once: what LangGraph is for.
"""

from __future__ import annotations

import json
import operator
import sys
import time
from functools import lru_cache
from typing import Annotated, TypedDict

import numpy as np
from langgraph.graph import END, StateGraph

from rag.embed import embed_passages, embed_query
from rag.ingest import ROOT
from rag.llm import LLM

PROCEDURES = ROOT / "data" / "eval" / "procedures.jsonl"
SHORTLIST = 3


# ------------------------------------------------------------------------------- classify (code)


def classify(alignment: list[list[int]], n_steps: int, ordered: bool) -> list[dict]:
    """alignment[i] = documented steps that action i performs. Returns the deviations.

    skipped:   a step that no action performs.
    merged:    one action performs two or more steps.
    reordered: order the steps by the first action that performs them; the longest run that is
               already in increasing order was done in order, and every other step moved.
               (Longest increasing subsequence: the fewest steps that explain the disorder.)
    A step done across two actions is not a deviation, and neither is an action that matches no
    step (an extra action).
    """
    flags = []
    first: dict[int, int] = {}
    for i, steps in enumerate(alignment):
        for s in steps:
            first.setdefault(s, i)
        if len(set(steps)) >= 2:
            flags.append({"type": "merged", "steps": sorted(set(steps))})
    flags += [{"type": "skipped", "steps": [s]} for s in range(1, n_steps + 1) if s not in first]
    if ordered:
        sequence = sorted(first, key=lambda s: (first[s], s))
        in_order = set(longest_increasing(sequence))
        flags += [{"type": "reordered", "steps": [s]} for s in sequence if s not in in_order]
    return flags


def longest_increasing(seq: list[int]) -> list[int]:
    """Longest strictly increasing subsequence (O(n^2): procedures are short)."""
    if not seq:
        return []
    best = [1] * len(seq)
    before = [-1] * len(seq)
    for i in range(len(seq)):
        for j in range(i):
            if seq[j] < seq[i] and best[j] + 1 > best[i]:
                best[i], before[i] = best[j] + 1, j
    i = max(range(len(seq)), key=lambda k: best[k])
    out = []
    while i >= 0:
        out.append(seq[i])
        i = before[i]
    return out[::-1]


def explain(flag: dict, alignment: list[list[int]], procedure: dict, described: list[str]) -> str:
    """One sentence per flag, from the alignment, so a person can check it."""
    text = {s["n"]: s["text"] for s in procedure["steps"]}
    steps = flag["steps"]
    if flag["type"] == "skipped":
        return f"No action performs step {steps[0]} ({text[steps[0]]})."
    if flag["type"] == "merged":
        i = next(i for i, a in enumerate(alignment) if set(steps) <= set(a))
        return f"Action {i + 1} ({described[i]!r}) performs steps {', '.join(map(str, steps))} at once."
    s = steps[0]
    at = next(i for i, a in enumerate(alignment) if s in a)
    return f"Step {s} ({text[s]}) is done in action {at + 1} ({described[at]!r}), out of order."


# ------------------------------------------------------------------------------- LLM steps


def number(lines: list[str]) -> str:
    return "\n".join(f"{i}. {line}" for i, line in enumerate(lines, 1))


def show_procedure(p: dict) -> str:
    order = "in this order" if p["ordered"] else "any order"
    return f"DOCUMENTED PROCEDURE: {p['title']} ({order})\n" + number(
        [s["text"] for s in p["steps"]]
    )


def ask(llm: LLM, system: str, user: str, schema: dict, usage: list[dict], max_tokens=600) -> dict:
    reply = llm.chat(system, user, max_tokens=max_tokens, schema=schema)
    usage.append({"prompt_tokens": reply.prompt_tokens, "output_tokens": reply.output_tokens,
                  "seconds": reply.seconds})  # fmt: skip
    return json.loads(reply.text)


CHOOSE = """You decide which documented procedure a technician was carrying out.

Choose a procedure only if the actions are clearly an attempt at that procedure. The technician may
have skipped, merged or reordered steps, so not every step has to appear. If the actions are a
different task, even a related one on the same equipment, answer "none"."""

ALIGN = """You match what a technician did with the steps of a documented procedure.

For every action, list the numbers of the documented steps that this action performs.
- Match by meaning: the technician uses other words than the document.
- Most actions perform exactly one step. List two or more steps only if this one action clearly
  does all of them.
- An action that matches no documented step (an extra action, such as putting on gloves) gets [].
- Two actions may each do part of the same step.
- Don't use the position of an action to decide: an action can perform any step, also one from
  earlier or later in the procedure.
- A step that no action performs is simply not listed.
"why" is a few words. "steps" are numbers of documented steps."""

LOCATE = """You check whether a technician performed one documented step, and in which action.

An action performs the step only if it does what the step says; a related action is not enough.
Answer with the numbers of the actions that perform the step, or [] if none does.
"why" is a few words."""

CONFIRM = """You check one action of a technician against some steps of a documented procedure.

For each listed step, say whether this one action performs it. It performs a step only if it does
what the step says; a related or preparatory action is not enough. "why" is a few words."""


def _object(**props) -> dict:
    return {"type": "object", "properties": props, "required": list(props),
            "additionalProperties": False}  # fmt: skip


INTS = {"type": "array", "items": {"type": "integer"}}
WHY = {"type": "string"}


def choose_procedure(llm, library, described, task, usage) -> tuple[dict | None, list[dict]]:
    """Shortlist by embeddings, then the LLM picks one or none.

    Two variants were tried on dev and dropped, as neither was better (18 of 20 right, like this
    one, and 17 of 20): first naming the equipment and task, and two yes/no questions per
    candidate. The 8B model wrote "forklift battery replacement" and still picked the CLICK battery.
    """
    vectors, procedures = library
    query = (task + "\n" if task else "") + "\n".join(described)
    scores = vectors @ embed_query(query)
    ranked = [procedures[i] for i in np.argsort(-scores)[:SHORTLIST]]
    shortlist = [{"id": p["id"], "score": round(float(scores[procedures.index(p)]), 3)}
                 for p in ranked]  # fmt: skip
    options = "\n\n".join(f"[{p['id']}]\n{show_procedure(p)}" for p in ranked)
    task_line = f"TASK, AS THE TECHNICIAN NAMED IT: {task}\n\n" if task else ""
    user = f"{options}\n\n{task_line}WHAT THE TECHNICIAN DID:\n{number(described)}"
    schema = _object(why=WHY, procedure={"enum": [p["id"] for p in ranked] + ["none"]})
    picked = ask(llm, CHOOSE, user, schema, usage, max_tokens=200)["procedure"]
    return next((p for p in ranked if p["id"] == picked), None), shortlist


def align(llm, procedure, described, usage) -> list[list[int]]:
    user = f"{show_procedure(procedure)}\n\nWHAT THE TECHNICIAN DID, IN TIME ORDER:\n{number(described)}"
    schema = _object(actions={"type": "array", "items": _object(action={"type": "integer"},
                                                                 why=WHY, steps=INTS)})  # fmt: skip
    reply = ask(llm, ALIGN, user, schema, usage, max_tokens=150 + 60 * len(described))
    return clean_alignment(reply["actions"], len(described), len(procedure["steps"]))


def clean_alignment(actions: list[dict], n_actions: int, n_steps: int) -> list[list[int]]:
    """Trust nothing: ignore actions and steps that don't exist, keep one list per action."""
    out: list[list[int]] = [[] for _ in range(n_actions)]
    for a in actions:
        if 1 <= a.get("action", 0) <= n_actions:
            i = a["action"] - 1
            out[i] = sorted({s for s in a.get("steps", []) if 1 <= s <= n_steps} | set(out[i]))
    return out


def recheck(llm, procedure, described, alignment, flags, usage) -> tuple[list[list[int]], list]:
    """Ask again about the decisions behind each flag. First find every skipped or reordered step
    (where is it done, if anywhere?), then confirm every action that does several steps, including
    ones the first part just created."""
    alignment = [list(a) for a in alignment]
    log = []
    steps = {s["n"]: s["text"] for s in procedure["steps"]}
    context = f"{show_procedure(procedure)}\n\nWHAT THE TECHNICIAN DID, IN TIME ORDER:\n{number(described)}"
    to_find = sorted({f["steps"][0] for f in flags if f["type"] in ("skipped", "reordered")})
    for s in to_find:
        user = f"{context}\n\nSTEP TO FIND: {s}. {steps[s]}"
        found = ask(llm, LOCATE, user, _object(why=WHY, actions=INTS), usage, max_tokens=150)
        actions = sorted({a for a in found["actions"] if 1 <= a <= len(described)})
        was_in = [i + 1 for i, a in enumerate(alignment) if s in a]
        for a in alignment:
            if s in a:
                a.remove(s)
        for a in actions:
            alignment[a - 1] = sorted(set(alignment[a - 1]) | {s})
        log.append({"step": s, "was_in": was_in, "found_in": actions})
    for i, a in enumerate(alignment):
        if len(a) < 2:
            continue
        listed = "\n".join(f"{s}. {steps[s]}" for s in a)
        user = f"{context}\n\nACTION {i + 1}: {described[i]}\n\nSTEPS TO CHECK:\n{listed}"
        schema = _object(steps={"type": "array", "items": _object(
            step={"type": "integer"}, why=WHY, performed={"type": "boolean"})})  # fmt: skip
        reply = ask(llm, CONFIRM, user, schema, usage, max_tokens=80 + 50 * len(a))
        kept = [r["step"] for r in reply["steps"] if r["performed"] and r["step"] in a]
        if kept:  # "performs none of them" contradicts the alignment: inconclusive, keep it
            alignment[i] = sorted(set(kept))
        log.append({"action": i + 1, "steps": a, "confirmed": kept})
    return alignment, log


# ------------------------------------------------------------------------------- the graph


class State(TypedDict, total=False):
    described: list[str]
    task: str
    procedure: dict | None  # given (to test the comparison alone) or found by find_procedure
    shortlist: list[dict]
    alignment: list[list[int]]
    first_alignment: list[list[int]]
    flags: list[dict]
    first_flags: list[dict]
    checks: list[dict]
    checked: bool
    usage: Annotated[list[dict], operator.add]  # one entry per LLM call; nodes add to it


def load_procedures() -> list[dict]:
    with PROCEDURES.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@lru_cache(maxsize=1)
def procedure_library() -> tuple[np.ndarray, list[dict]]:
    procedures = load_procedures()
    texts = [f"{p['title']}\n" + "\n".join(s["text"] for s in p["steps"]) for p in procedures]
    return embed_passages(texts), procedures


def build_graph(llm: LLM, use_recheck: bool = False):
    def find_procedure(state: State) -> dict:
        if state.get("procedure"):
            return {}
        usage: list[dict] = []
        found, shortlist = choose_procedure(
            llm, procedure_library(), state["described"], state.get("task", ""), usage
        )
        return {"procedure": found, "shortlist": shortlist, "usage": usage}

    def align_node(state: State) -> dict:
        usage: list[dict] = []
        alignment = align(llm, state["procedure"], state["described"], usage)
        return {"alignment": alignment, "first_alignment": alignment, "usage": usage}

    def classify_node(state: State) -> dict:
        p = state["procedure"]
        flags = classify(state["alignment"], len(p["steps"]), p["ordered"])
        return {"flags": flags} if state.get("checked") else {"flags": flags, "first_flags": flags}

    def recheck_node(state: State) -> dict:
        usage: list[dict] = []
        alignment, log = recheck(
            llm,
            state["procedure"],
            state["described"],
            state["alignment"],
            state["flags"],
            usage,
        )
        return {"alignment": alignment, "checks": log, "checked": True, "usage": usage}

    graph = StateGraph(State)
    graph.add_node("find_procedure", find_procedure)
    graph.add_node("align", align_node)
    graph.add_node("classify", classify_node)
    graph.add_node("recheck", recheck_node)
    graph.set_entry_point("find_procedure")
    graph.add_conditional_edges(
        "find_procedure",
        lambda s: "align" if s.get("procedure") else END,
        ["align", END],
    )
    graph.add_edge("align", "classify")
    graph.add_conditional_edges(
        "classify",
        lambda s: "recheck" if use_recheck and s["flags"] and not s.get("checked") else END,
        ["recheck", END],
    )
    graph.add_edge("recheck", "classify")
    return graph.compile()


def check_procedure(
    described: list[str], task: str = "", procedure: dict | None = None,
    llm: LLM | None = None, use_recheck: bool = False,
) -> dict:  # fmt: skip
    """The tool the API and the UI call. Returns the deviations with explanations and pages."""
    start = time.perf_counter()
    state = build_graph(llm or LLM(), use_recheck).invoke(
        {"described": described, "task": task, "procedure": procedure, "usage": []}
    )
    p = state.get("procedure")
    report = {
        "procedure": None if p is None else
        {k: p[k] for k in ("id", "title", "doc_id", "pages", "ordered")},
        "shortlist": state.get("shortlist", []),
        "deviations": [],
        "alignment": state.get("alignment", []),
        "first_alignment": state.get("first_alignment", []),
        "first_flags": state.get("first_flags", []),
        "checks": state.get("checks", []),
        "llm_calls": len(state["usage"]),
        "prompt_tokens": sum(u["prompt_tokens"] for u in state["usage"]),
        "output_tokens": sum(u["output_tokens"] for u in state["usage"]),
        "seconds": round(time.perf_counter() - start, 2),
    }  # fmt: skip
    if p is None:
        report["message"] = "No documented procedure in the library matches these actions."
        return report
    pages = {s["n"]: s["page"] for s in p["steps"]}
    for f in state["flags"]:
        report["deviations"].append(f | {
            "explanation": explain(f, state["alignment"], p, described),
            "pages": sorted({pages[s] for s in f["steps"]}),
        })  # fmt: skip
    return report


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    described = [  # made up for the demo; not one of the evaluation cases
        "Told the operators the saw was going down for a blade change",
        "Switched the saw off and opened the disconnect in one go",
        "Hung my lock and tag on the disconnect",
        "Pressed start: nothing happened",
    ]
    report = check_procedure(described, task="blade change")
    p = report["procedure"]
    print(
        "Procedure:", "none found" if p is None else f"{p['title']} ({p['doc_id']} p{p['pages']})"
    )
    for d in report["deviations"]:
        print(f"- {d['type']} {d['steps']} (p{d['pages']}): {d['explanation']}")
    print(f"{report['llm_calls']} LLM calls, {report['seconds']} s")


if __name__ == "__main__":
    main()

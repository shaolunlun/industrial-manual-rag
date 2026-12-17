"""Check 20 judge verdicts by hand, without seeing what the judge said.

    uv run streamlit run scripts/hand_check.py          # answer them
    uv run python scripts/hand_check.py --sample        # draw the 20 cases (once, after judging)
    uv run python scripts/hand_check.py --agreement     # compare with the judge

The sample takes as many good as bad verdicts from each check. A plain random sample would be
mostly good verdicts, and a judge that always says "good" would agree with almost all of them.
Because of this, the report also weights the agreement back to the real mix of verdicts.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict

from rag.chunk import chunks_path, load_chunks
from rag.evaluate import EXPERIMENTS, load_questions, rate, read_jsonl
from rag.generate import make_sources
from rag.judge import split_claims
from rag.retrieve import Hit

RUN = EXPERIMENTS / "results" / "baseline" / "dev"
OUT = RUN / "hand_check.json"
AGREEMENT = RUN / "hand_check_agreement.json"
PER_VERDICT = {"cited": 4, "key_point": 4, "consistent": 2}  # x 2 verdicts = 20
SEED = 42


def judged() -> list[dict]:
    """Verdicts the LLM really gave: not the ones code filled in for missing citations."""
    rows = read_jsonl(RUN / "judgements.jsonl")
    return [
        {"index": i, **v}
        for i, v in enumerate(rows)
        if v["check"] in PER_VERDICT and v["ok"] is not None and v["reason"] != "no citation"
    ]


def draw_sample() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: drawing again would throw away your answers")
    rng, groups = random.Random(SEED), defaultdict(list)
    for v in judged():
        groups[v["check"], v["ok"]].append(v)
    picked = []
    for check, n in PER_VERDICT.items():
        good, bad = groups[check, True], groups[check, False]
        n_bad = min(n, len(bad))  # if there are too few bad ones, fill up with good ones
        picked += rng.sample(bad, n_bad) + rng.sample(good, min(2 * n - n_bad, len(good)))
    rng.shuffle(picked)
    OUT.write_text(json.dumps([{"index": v["index"], "owner": None, "note": ""} for v in picked],
                              indent=1) + "\n", encoding="utf-8")  # fmt: skip
    print(f"drew {len(picked)} verdicts")


def agreement() -> dict:
    by_index = {v["index"]: v for v in judged()}
    sample = [s for s in json.loads(OUT.read_text(encoding="utf-8")) if s["owner"] is not None]
    pairs = [(by_index[s["index"]], s) for s in sample]
    n = len(pairs)
    if not n:
        raise SystemExit("nothing checked yet")
    same = sum(v["ok"] == s["owner"] for v, s in pairs) / n
    judge_good = sum(v["ok"] for v, _ in pairs) / n
    owner_good = sum(s["owner"] for _, s in pairs) / n
    chance = judge_good * owner_good + (1 - judge_good) * (1 - owner_good)
    # Weight each group of the sample by how common it is among all verdicts.
    total, groups, weighted = len(by_index), defaultdict(list), 0.0
    for v, s in pairs:
        groups[v["check"], v["ok"]].append(v["ok"] == s["owner"])
    covered = 0
    for (check, ok), agree in groups.items():
        size = sum(v["check"] == check and v["ok"] == ok for v in by_index.values())
        weighted, covered = weighted + size * sum(agree) / len(agree), covered + size
    result = {
        "checked": n,
        "agreement": rate([v["ok"] == s["owner"] for v, s in pairs]),
        "cohens_kappa": round((same - chance) / (1 - chance), 3) if chance < 1 else None,
        "agreement_weighted_to_all_verdicts": round(weighted / covered, 3),
        "verdicts_covered": f"{covered} of {total}",
        "by_check": {
            f"{check}, judge said {'good' if ok else 'bad'}": f"{sum(a)} of {len(a)}"
            for (check, ok), a in sorted(groups.items())
        },
    }
    print(json.dumps(result, indent=1))
    # The verdicts are copied, so this file still makes sense if the answers are judged again.
    result["verdicts"] = [
        {"id": v["id"], "check": v["check"], "item": v["item"], "judge": v["ok"], "owner": s["owner"]}
        for v, s in pairs
    ]
    AGREEMENT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for v, s in pairs:
        if v["ok"] != s["owner"]:
            print(f"\nDISAGREE {v['id']} {v['check']}: judge {v['ok']}, owner {s['owner']} {s['note']}"
                  f"\n  {v['item'][:300]}\n  judge: {v['reason'][:300]}")  # fmt: skip
    return result


# ---------------------------------------------------------------- the app

ASK = {
    "cited": ("Does the source text support the claim?", "Yes, supported", "No, not fully"),
    "key_point": ("Does the answer state this fact?", "Yes, it's there", "No, missing or only part"),
    "consistent": (
        "Does the answer contradict the reference answer?",
        "No contradiction",
        "Yes, it contradicts",
    ),
}
HINT = {
    "cited": "Every detail of the claim must be in the source. If one number or condition isn't, choose No. "
    "Ignore what you know from elsewhere.",
    "key_point": "Other words are fine. Judge only whether the fact is in the answer.",
    "consistent": "Missing or extra information is fine. Only things that can't both be true count.",
}


def app() -> None:
    import streamlit as st

    st.set_page_config(page_title="Hand check of judge verdicts", layout="wide")
    if not OUT.exists():
        st.error("No sample yet. Run: uv run python scripts/hand_check.py --sample")
        return
    sample = json.loads(OUT.read_text(encoding="utf-8"))
    by_index = {v["index"]: v for v in judged()}
    left = [i for i, s in enumerate(sample) if s["owner"] is None]
    st.progress(1 - len(left) / len(sample), f"{len(sample) - len(left)} of {len(sample)} checked")
    if not left:
        st.success("All done. Tell Claude, and it will compare your answers with the judge's.")
        if st.button("Go back and change the last one"):
            sample[st.session_state.get("last", len(sample) - 1)]["owner"] = None
            OUT.write_text(json.dumps(sample, indent=1) + "\n", encoding="utf-8")
            st.rerun()
        return

    i = left[0]
    v = by_index[sample[i]["index"]]
    q = next(q for q in load_questions("dev") if q["id"] == v["id"])
    row = next(r for r in read_jsonl(RUN / "answers.jsonl") if r["id"] == v["id"])
    title, yes, no = ASK[v["check"]]
    st.header(title)
    st.caption(HINT[v["check"]])
    st.markdown(f"**Question asked:** {q['question']}")
    claims = split_claims(row["text"])
    box, proof = st.columns(2)
    if v["check"] == "cited":
        chunks = {c.id: c for c in load_chunks(chunks_path(256, 32))}
        sources = make_sources([Hit(chunks[h["chunk_id"]], h["score"]) for h in row["hits"]])
        box.subheader("Claim")
        box.info(v["item"])
        line = next((c.line for c in claims if c.text == v["item"]), "")
        if line:
            box.caption(f"It is part of: {line}")
        proof.subheader("Source text")
        for s in sources:
            if s.number in v["sources"]:
                proof.caption(s.where())
                proof.code(s.text, language=None, wrap_lines=True)
    else:
        box.subheader("Fact to look for" if v["check"] == "key_point" else "Reference answer")
        box.info(v["item"] or q["answer"])
        proof.subheader("Answer from the system")
        for c in claims:
            proof.markdown(f"- {c.text}")

    # Next to the claim, so long source texts do not push the buttons off the screen.
    note = box.text_input("Note (optional)", key=f"note{i}")
    a, b = box.columns(2)
    for column, label, value in ((a, yes, True), (b, no, False)):
        if column.button(label, key=f"{label}{i}", width="stretch"):
            sample[i] |= {"owner": value, "note": note}
            OUT.write_text(json.dumps(sample, indent=1) + "\n", encoding="utf-8")
            st.session_state["last"] = i
            st.rerun()
    if "last" in st.session_state and box.button("Undo my last answer"):
        sample[st.session_state.pop("last")]["owner"] = None
        OUT.write_text(json.dumps(sample, indent=1) + "\n", encoding="utf-8")
        st.rerun()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--agreement", action="store_true")
    args = ap.parse_args()
    if args.sample:
        draw_sample()
    elif args.agreement:
        sys.stdout.reconfigure(encoding="utf-8")
        agreement()
    else:
        app()

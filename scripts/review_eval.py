"""Review the evaluation set: read each draft next to its manual page, then approve, edit or reject.

    uv run streamlit run scripts/review_eval.py

Every click saves straight to data/eval/*.jsonl, so you can stop and continue at any time.
"""

from __future__ import annotations

import json

import pymupdf
import streamlit as st
import yaml
from check_eval_set import EVAL, TYPES, check_deviations, check_questions, load, norm

from rag.ingest import RAW_DIR, SOURCES, load_pages

st.set_page_config(page_title="Evaluation set review", layout="wide")


@st.cache_data
def corpus() -> tuple[dict, dict, dict]:
    pages = load_pages()
    text = {(p.doc_id, p.page): "\n".join(b.text for b in p.blocks) for p in pages}
    labels = {(p.doc_id, p.page): p.label for p in pages}
    sources = yaml.safe_load(SOURCES.read_text(encoding="utf-8"))["sources"]
    return text, labels, {s["id"]: s for s in sources}


@st.cache_data(max_entries=60)
def page_image(doc_id: str, page: int) -> bytes:
    with pymupdf.open(RAW_DIR / DOCS[doc_id]["filename"]) as pdf:
        return pdf[page - 1].get_pixmap(dpi=130).tobytes("png")


def save(name: str, rows: list[dict]) -> None:
    path = EVAL / f"{name}.jsonl"
    tmp = path.with_suffix(".tmp")  # write fully first, so a crash can't leave half a file
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def lines(text: str) -> list[str]:
    return [s.strip() for s in text.splitlines() if s.strip()]


def show_page(doc_id: str, page: int, quote: str = "") -> None:
    if (doc_id, page) not in TEXT:
        st.warning(f"There is no page {page} in {doc_id}.")
        return
    label = LABELS[doc_id, page]
    st.caption(f"{DOCS[doc_id]['title']}, PDF p. {page}" + (f" (printed {label})" if label else ""))
    if quote:
        found = norm(quote) in norm(TEXT[doc_id, page])
        (st.success if found else st.error)(
            f"Quote {'is' if found else 'is NOT'} on this page: “{quote}”"
        )
    st.image(page_image(doc_id, page), width="stretch")


def pick(name: str, rows: list[dict], title) -> int | None:
    """Sidebar: progress, filter and the list. Returns the index of the chosen row."""
    done = sum(r["status"] != "draft" for r in rows)
    st.sidebar.progress(done / len(rows), f"{done} of {len(rows)} reviewed")
    show = st.sidebar.radio("Show", ["To review", "All", "Mine", "Rejected"], horizontal=True)
    keep = {
        "To review": lambda r: r["status"] == "draft",
        "All": lambda r: True,
        "Mine": lambda r: r["author"] == "owner",
        "Rejected": lambda r: r["status"] == "rejected",
    }[show]
    options = [i for i, r in enumerate(rows) if keep(r)]
    if not options:
        return None
    mark = {"draft": "○", "approved": "✓", "rejected": "✗"}
    return st.sidebar.radio(
        "Entry", options, format_func=lambda i: f"{mark[rows[i]['status']]} {title(rows[i])}",
        key=f"pick-{name}-{show}",
    )  # fmt: skip


def decide(name: str, rows: list[dict], i: int, new: dict, problems: list[str]) -> None:
    """The three buttons. `new` is the row as it stands in the form."""
    old = rows[i]
    content = [k for k in new if k not in ("status", "edited", "author", "notes")]
    new["edited"] = old["edited"] or (
        old["author"] == "claude" and any(new[k] != old[k] for k in content)
    )
    for p in problems:
        st.error(p)
    a, b, c = st.columns(3)
    status = None
    if a.button("Approve", type="primary", width="stretch", disabled=bool(problems)):
        status = "approved"
    if b.button("Save, decide later", width="stretch"):
        status = "draft"
    if c.button("Reject", width="stretch"):
        status = "rejected"
    if status:
        rows[i] = new | {"status": status}
        save(name, rows)
        st.rerun()


def review_questions() -> None:
    rows = load("questions")
    if st.sidebar.button("＋ Add my own question", width="stretch"):
        number = max(int(r["id"][1:]) for r in rows) + 1
        rows.append(
            dict(id=f"q{number:03d}", type="fact", question="", answer="", key_points=[],
                 evidence=[], author="owner", status="draft", edited=False, notes="", absent=[])
        )  # fmt: skip
        save("questions", rows)
        st.sidebar.success(f"Added q{number:03d} at the bottom of the list.")
    i = pick("questions", rows, lambda r: f"{r['id']} {r['question'][:48] or '(new)'}")
    if i is None:
        st.info("Nothing here.")
        return
    q, key = rows[i], rows[i]["id"]

    left, right = st.columns([5, 6])
    with left:
        st.subheader(f"{key} · {q['status']}")
        if q["notes"]:
            st.info(q["notes"])
        question = st.text_area("Question", q["question"], key=f"{key}-q", height=80)
        types = sorted(TYPES)
        type_ = st.selectbox("Type", types, types.index(q["type"]), key=f"{key}-t")
        new = q | {"question": question.strip(), "type": type_}
        if type_ == "unanswerable":
            st.write("The right response is a refusal. Terms that must not occur in any manual:")
            absent = st.text_area("One per line", "\n".join(q.get("absent", [])), key=f"{key}-x")
            new |= {"answer": None, "key_points": [], "evidence": [], "absent": lines(absent)}
        else:
            answer = st.text_area("Correct answer", q["answer"] or "", key=f"{key}-a", height=150)
            points = st.text_area(
                "Key points, one per line (an answer is complete if it has all of them)",
                "\n".join(q["key_points"]), key=f"{key}-k", height=150,
            )  # fmt: skip
            st.write("Evidence: same part number = either page is fine")
            table = st.data_editor(
                q["evidence"] or [dict(part=1, doc_id=next(iter(DOCS)), page=1, quote="")],
                num_rows="dynamic", key=f"{key}-e", width="stretch",
                column_config={
                    "doc_id": st.column_config.SelectboxColumn("document", options=list(DOCS)),
                    "page": st.column_config.NumberColumn("PDF page", min_value=1, step=1),
                    "quote": st.column_config.TextColumn("words on that page", width="large"),
                },
            )  # fmt: skip
            evidence = [
                dict(part=int(e["part"] or 1), doc_id=e["doc_id"], page=int(e["page"]),
                     quote=e["quote"].strip())
                for e in table if e.get("doc_id") and e.get("page") and e.get("quote")
            ]  # fmt: skip
            new |= {"answer": answer.strip(), "key_points": lines(points), "evidence": evidence}
        mine = st.checkbox("I wrote this question", q["author"] == "owner", key=f"{key}-m")
        new["author"] = "owner" if mine else "claude"
        new["notes"] = st.text_input("Notes", q["notes"], key=f"{key}-n")
        problems = check_questions([new], TEXT)
        if not new["question"]:
            problems.append("The question is empty.")
        decide("questions", rows, i, new, problems)

    with right:
        if new["evidence"]:
            tabs = st.tabs([f"{e['doc_id']} p{e['page']}" for e in new["evidence"]])
            for tab, e in zip(tabs, new["evidence"]):
                with tab:
                    show_page(e["doc_id"], e["page"], e["quote"])
        else:
            st.write("Look something up:")
            term = st.text_input("Find in all manuals", key=f"{key}-find")
            hits = [k for k, t in TEXT.items() if term and norm(term) in norm(t)]
            if term:
                st.write(f"Found on {len(hits)} pages")
            if hits:
                chosen = st.selectbox("Page", hits, format_func=lambda k: f"{k[0]} p{k[1]}")
                show_page(*chosen)


def review_deviations() -> None:
    rows, procedures = load("deviations"), load("procedures")
    i = pick("deviations", rows, lambda r: f"{r['id']} {r['procedure']}")
    if i is None:
        st.info("Nothing here.")
        return
    d, key = rows[i], rows[i]["id"]
    proc = next((p for p in procedures if p["id"] == d["procedure"]), None)
    left, right = st.columns([5, 6])
    with left:
        st.subheader(f"{key} · {d['status']} · {d['split']}")
        if d["notes"]:
            st.info(d["notes"])
    if proc is None:
        with left:
            st.write("**No documented procedure**: the checker should say it has none.")
            st.markdown("\n".join(f"- {a}" for a in d["described"]))
            decide("deviations", rows, i, dict(d), [])
        return
    with left:
        st.write(f"**Documented: {proc['title']}**" + ("" if proc["ordered"] else " (any order)"))
        st.markdown("\n".join(f"{s['n']}. {s['text']}" for s in proc["steps"]))
        described = st.text_area(
            "What the technician did, one action per line", "\n".join(d["described"]),
            key=f"{key}-d", height=210,
        )  # fmt: skip
        st.write("Expected flags (step numbers refer to the documented steps; empty = no deviation)")
        table = st.data_editor(
            [dict(type=e["type"], steps=", ".join(map(str, e["steps"]))) for e in d["expected"]]
            or [dict(type=None, steps="")],
            num_rows="dynamic", key=f"{key}-e", width="stretch",
            column_config={
                "type": st.column_config.SelectboxColumn(
                    options=["skipped", "merged", "reordered"]
                ),
            },
        )  # fmt: skip
        problems, expected = [], []
        for e in table:
            if not e.get("type"):
                continue
            try:
                steps = [int(s) for s in str(e.get("steps") or "").split(",")]
                expected.append(dict(type=e["type"], steps=steps))
            except ValueError:
                problems.append(f"Write the steps for '{e['type']}' as numbers, like 3, 4")
        new = d | {"described": lines(described), "expected": expected}
        mine = st.checkbox("I wrote this case", d["author"] == "owner", key=f"{key}-m")
        new["author"] = "owner" if mine else "claude"
        new["notes"] = st.text_input("Notes", d["notes"], key=f"{key}-n")
        decide("deviations", rows, i, new, problems + check_deviations([new], procedures, TEXT))
    with right:
        tabs = st.tabs([f"p{p}" for p in proc["pages"]])
        for tab, page in zip(tabs, proc["pages"]):
            with tab:
                show_page(proc["doc_id"], page)


TEXT, LABELS, DOCS = corpus()
what = st.sidebar.radio("Review", ["Questions", "Procedure deviations"])
if what == "Questions":
    review_questions()
else:
    review_deviations()

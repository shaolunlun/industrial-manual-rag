"""Check the ingestion output: is any text lost, and are numbered procedures kept whole?

    uv run python scripts/check_ingestion.py      # after rag.ingest and rag.chunk

Loss is measured against the raw PDF text. Letters are compared instead of words, because rejoining "requir-/ing" changes the word count
but not the letters. Removed headers and footers are not counted; anything else that is lost is a bug. This cannot detect text in the wrong order.
"""

from __future__ import annotations

import re
import sys
from collections import Counter

import pymupdf
import yaml

from rag.chunk import STANDARD_SIZES, chunks_path, load_chunks
from rag.ingest import (
    RAW_DIR,
    SOURCES,
    Page,
    clean_chars,
    find_furniture,
    load_pages,
    read_lines,
    split_furniture,
)


def letters(text: str) -> Counter:
    return Counter(c for c in clean_chars(text.replace("\n", " ")) if c.isalnum())


def numbered_procedures(pages: list[Page]) -> list[tuple[str, list[str]]]:
    """(doc_id, steps) for every run of list items numbered 1, 2, 3, ... with 3+ steps.

    Only lists in the body text; procedures inside table cells are part of a table record.
    """
    found: list[tuple[str, list[str]]] = []
    doc_id, steps = "", []
    for page in pages:
        for block in page.blocks:
            m = re.match(r"\(?(\d{1,2})[.)]\s", block.text) if block.kind == "list" else None
            number = int(m[1]) if m else 0
            if number == 1 or page.doc_id != doc_id:
                found.append((doc_id, steps))
                doc_id, steps = page.doc_id, []
            if number == len(steps) + 1:
                steps.append(block.text)
    found.append((doc_id, steps))
    return [(d, s) for d, s in found if len(s) >= 3]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    pages = {(p.doc_id, p.page): p for p in load_pages()}
    total = lost_total = label_total = 0
    worst = []
    for s in yaml.safe_load(SOURCES.read_text(encoding="utf-8"))["sources"]:
        with pymupdf.open(RAW_DIR / s["filename"]) as doc:
            raw = [(read_lines(p), p.rect.height) for p in doc]
        furniture = find_furniture(raw)
        for i, (lines, height) in enumerate(raw, start=1):
            page = pages[s["id"], i]
            if page.skipped:
                continue
            content, _ = split_furniture(lines, height, furniture)
            source = letters(" ".join(ln.text for ln in content))
            labels = letters(" ".join(page.figure_labels))
            kept = letters(" ".join(b.text for b in page.blocks)) + labels
            lost = sum((source - kept).values())
            total += source.total()
            lost_total += lost
            label_total += labels.total()
            worst.append((lost, source.total(), s["id"], i))
    print(f"content characters: {total}")
    print(f"  set aside as figure labels: {label_total} ({label_total / total:.2%})")
    print(f"  lost: {lost_total} ({lost_total / total:.3%})")
    for lost, size, doc_id, page_no in sorted(worst, reverse=True)[:8]:
        if lost:
            print(f"  {doc_id} p.{page_no}: {lost} of {size}")

    procedures = numbered_procedures(list(pages.values()))
    print(f"\nnumbered procedures (3+ steps) in the body text: {len(procedures)}")
    for size, overlap in STANDARD_SIZES.items():
        chunks = load_chunks(chunks_path(size, overlap))
        whole = sum(
            any(c.doc_id == doc and all(step in c.text for step in steps) for c in chunks)
            for doc, steps in procedures
        )
        print(f"  size {size}: {whole} of {len(procedures)} complete in one chunk")
    return 1 if lost_total / total > 0.005 else 0


if __name__ == "__main__":
    sys.exit(main())

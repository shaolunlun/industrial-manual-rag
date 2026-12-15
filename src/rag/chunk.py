"""Chunking: pages of blocks -> overlapping chunks that know which page each part came from.

    uv run python -m rag.chunk                          # the three standard sizes
    uv run python -m rag.chunk --size 256 --overlap 32  # one setting

Method: structure-aware packing. Cut the document into units that should stay whole (a sentence,
a list item, a table record, a heading), then pack consecutive units into a chunk until the next
one would not fit. Sizes are in tokens, counted with the embedding model's own tokenizer, because
that model silently ignores everything past its limit (bge-small: 512 tokens, MiniLM: 256).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import groupby
from pathlib import Path

from tokenizers import Tokenizer

from rag.ingest import ROOT, Block, Page, load_pages

# bge-small-en-v1.5 and all-MiniLM-L6-v2 share this vocabulary, so one count is right for both.
TOKENIZER = "BAAI/bge-small-en-v1.5"
SPECIAL_TOKENS = 2  # [CLS] and [SEP], added around every text at embedding time
STANDARD_SIZES = {128: 16, 256: 32, 512: 64}  # size -> overlap (one eighth)

SENTENCE_BREAK = re.compile(r"(?<=[.!?;:])\s+(?=[A-Z“•(\d])")


@dataclass
class Unit:
    """The smallest piece the packer moves around."""

    text: str
    tokens: int
    page: int
    label: str
    section: str  # nearest heading at or above this unit
    heading: bool
    leads: bool  # heading or table header: belongs with what follows it
    block: int  # units of the same block are joined by a space, others by a newline


@dataclass
class Chunk:
    id: str  # e.g. "osha3120:256:0012"
    doc_id: str
    title: str
    section: str
    text: str
    tokens: int
    pages: list[int]  # PDF pages covered, in order
    labels: list[str]  # the matching printed page numbers ("" where none is printed)
    spans: list[list[int]]  # [page, start, end]: text[start:end] comes from that page


@lru_cache(maxsize=1)
def _tokenizer() -> Tokenizer:
    tok = Tokenizer.from_pretrained(TOKENIZER)
    tok.no_truncation()
    tok.no_padding()
    return tok


def count_tokens(text: str) -> int:
    return len(_tokenizer().encode(text, add_special_tokens=False).ids)


def split_block(block: Block, budget: int, count: Callable[[str], int]) -> list[str]:
    """Prose -> sentences. List items and table records stay whole unless they exceed budget."""
    if block.kind != "text" and count(block.text) <= budget:
        return [block.text]
    # A table record that must be cut repeats its key, so "Reset method | Manual reset" never
    # ends up in a chunk that doesn't say which fault code it belongs to.
    prefix = f"{block.key} (cont.) | " if block.kind == "table" and block.key else ""
    room = budget - count(prefix)
    pieces: list[str] = []
    for sentence in SENTENCE_BREAK.split(block.text):
        if count(sentence) <= room:
            pieces.append(sentence)
            continue
        words: list[str] = []  # last resort: a single "sentence" longer than a whole chunk
        for word in sentence.split():
            if words and count(" ".join([*words, word])) > room:
                pieces.append(" ".join(words))
                words = []
            words.append(word)
        pieces.append(" ".join(words))
    if not prefix:
        return pieces
    # Pack the pieces here, because each continuation needs the prefix exactly once.
    packed = [pieces[0]]
    for piece in pieces[1:]:
        if count(f"{packed[-1]} {piece}") <= budget:
            packed[-1] += f" {piece}"
        else:
            packed.append(prefix + piece)
    return packed


def make_units(pages: list[Page], budget: int, count: Callable[[str], int]) -> list[Unit]:
    units: list[Unit] = []
    section, block_no = "", 0
    for page in pages:
        for block in page.blocks:
            block_no += 1
            if block.kind == "heading":
                section = block.text
            for text in split_block(block, budget, count):
                heading = block.kind == "heading"
                leads = heading or block.kind == "table_header"
                units.append(
                    Unit(text, count(text), page.page, page.label, section, heading, leads, block_no)
                )
    return units


def _join(units: list[Unit]) -> tuple[str, list[list[int]]]:
    """Chunk text plus [page, start, end] for each run of units from the same page."""
    text, spans, previous = "", [], None
    for page, run in groupby(units, key=lambda u: u.page):
        start = None
        for u in run:
            if previous is not None:
                text += " " if u.block == previous.block else "\n"
            if start is None:
                start = len(text)
            text += u.text
            previous = u
        spans.append([page, start, len(text)])
    return text, spans


def chunk_document(
    pages: list[Page], size: int, overlap: int, count: Callable[[str], int] = count_tokens
) -> list[Chunk]:
    """Chunk one document. Chunks may cross pages, since procedures do; spans keep them citable."""
    budget = size - SPECIAL_TOKENS
    if not 0 <= overlap < budget:
        raise ValueError("overlap must be smaller than the chunk size")
    chunks: list[Chunk] = []

    def emit(units: list[Unit], n_overlap: int) -> None:
        # A few headings or table headers on their own answer nothing, yet they match every
        # question about their table and crowd real chunks out of the top k.
        if all(u.leads for u in units[n_overlap:]) and sum(u.tokens for u in units) <= budget / 2:
            return
        text, spans = _join(units)
        sections: Counter = Counter()  # label the chunk with the section most of it comes from
        for u in units[n_overlap:]:
            sections[u.section] += u.tokens
        section = sections.most_common(1)[0][0]
        labels = {u.page: u.label for u in units}
        chunk_id = f"{pages[0].doc_id}:{size}:{len(chunks):04d}"
        tokens = sum(u.tokens for u in units)
        chunks.append(
            Chunk(chunk_id, pages[0].doc_id, pages[0].title, section, text, tokens,
                  list(labels), list(labels.values()), spans)
        )  # fmt: skip

    current: list[Unit] = []
    n_old = 0  # how many units at the front of `current` are overlap from the previous chunk
    for unit in make_units(pages, budget, count):
        used = sum(u.tokens for u in current)
        too_big = used + unit.tokens > budget
        # Prefer to start a new section in a new chunk, unless the current one is still small.
        new_section = unit.heading and used >= budget / 2
        if len(current) > n_old and (too_big or new_section):
            # Don't strand a heading at the end of a chunk: move it to the next one, if it fits.
            cut = len(current)
            while (
                cut > n_old + 1
                and current[cut - 1].leads
                and sum(u.tokens for u in current[cut - 1 :]) + unit.tokens <= budget
            ):
                cut -= 1
            done, headings = current[:cut], current[cut:]
            emit(done, n_old)

            tail: list[Unit] = []
            if not new_section and not headings:
                while len(tail) < len(done) and (
                    sum(u.tokens for u in tail) + done[-len(tail) - 1].tokens <= overlap
                ):
                    tail.insert(0, done[-len(tail) - 1])
            while tail and sum(u.tokens for u in tail) + unit.tokens > budget:
                tail.pop(0)
            current, n_old = tail + headings, len(tail)
        current.append(unit)
    if len(current) > n_old:
        emit(current, n_old)
    return chunks


def chunk_corpus(pages: list[Page], size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for _, doc_pages in groupby(pages, key=lambda p: p.doc_id):
        chunks += chunk_document(list(doc_pages), size, overlap)
    return chunks


def chunks_path(size: int, overlap: int) -> Path:
    return ROOT / "data" / "processed" / f"chunks_{size}_{overlap}.jsonl"


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, help="max tokens per chunk, incl. [CLS] and [SEP]")
    ap.add_argument("--overlap", type=int, help="max tokens repeated (default: size / 8)")
    args = ap.parse_args()
    if args.size:
        overlap = args.size // 8 if args.overlap is None else args.overlap
        settings = {args.size: overlap}
    else:
        settings = STANDARD_SIZES

    pages = load_pages()
    print(f"{'size':>5}{'overlap':>8}{'chunks':>8}{'median':>8}{'max':>5}{'multi-page':>12}")
    for size, overlap in settings.items():
        chunks = chunk_corpus(pages, size, overlap)
        save_chunks(chunks, chunks_path(size, overlap))
        tokens = [c.tokens for c in chunks]
        multi = sum(len(c.pages) > 1 for c in chunks) / len(chunks)
        print(
            f"{size:>5}{overlap:>8}{len(chunks):>8}{statistics.median(tokens):>8.0f}"
            f"{max(tokens):>5}{multi:>12.1%}"
        )


if __name__ == "__main__":
    main()

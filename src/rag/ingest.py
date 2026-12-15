"""Ingestion: PDF -> clean, page-numbered blocks of text.

    uv run python -m rag.ingest        # data/raw/*.pdf -> data/processed/pages.jsonl

Each PDF page becomes a Page holding an ordered list of Blocks (heading, text, list item or
table record). Chunking is a separate step (chunk.py), so chunk sizes can be varied in the
ablation without parsing the PDFs again.

Every rule here exists because of something seen in this corpus:
  - headers/footers repeat on every page   -> found by position + repetition, then removed
  - printed page number != PDF page number -> both are kept (the footer tells us the printed one)
  - words split across lines ("requir-/ing") -> rejoined, checking the document's own vocabulary
  - tables of contents                      -> dropped (they match every query but answer none)
  - labels inside drawings                  -> kept in Page.figure_labels, but not in the text
  - ruled tables                            -> one block per record (a fault code stays together)
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pymupdf
import yaml

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ROOT / "data" / "sources.yaml"
RAW_DIR = ROOT / "data" / "raw"
PAGES_FILE = ROOT / "data" / "processed" / "pages.jsonl"

# Page furniture (headers/footers) lives in these bands, as fractions of page height.
HEADER_BAND = 0.065
FOOTER_BAND = 0.92

PAGE_LABEL = re.compile(r"(?:Page )?([A-Z\d]{1,2}–\d{1,3}|\d{1,3}|[ivx]{1,5})")
LIST_MARKER = re.compile(r"(?:[•▪■☑♦]|\(?\d{1,2}[.)]|\(?[a-z][.)]|[A-Z]\.)\s")
DOT_LEADER = re.compile(r"\.{2,}\s*\S{0,6}\d+\s*$|\.{5,}|�{2,}")
TABLE_CONTINUES = re.compile(r"(?:\(|.*table )?continued (?:on )?next page[.)]*", re.I)
SENTENCE_END = re.compile(r"[.!?:;)”\"]$")


@dataclass
class Block:
    kind: str  # "heading" | "text" | "list" | "table" | "table_header"
    text: str
    key: str = ""  # tables only: the record's leading cells, e.g. "ocA | 1"


@dataclass
class Page:
    doc_id: str
    title: str
    page: int  # 1-based position in the PDF file: unambiguous, opens with file.pdf#page=N
    label: str  # number printed on the page ("8", "3–12"), or "" if none is printed
    blocks: list[Block]
    figure_labels: list[str] = field(default_factory=list)
    skipped: str = ""  # why the page has no blocks, e.g. "table of contents"


@dataclass
class Line:
    text: str
    size: float
    bold: bool
    bbox: tuple[float, float, float, float]
    block: int  # index of the PDF text block the line came from


# ---------------------------------------------------------------- characters and words

_CHAR_MAP = str.maketrans(
    {
        "­": None,  # soft hyphen: an invisible "may break here" hint
        " ": " ",
        " ": " ",
        " ": " ",
        "\t": " ",
        "ﬀ": "ff",
        "ﬁ": "fi",
        "ﬂ": "fl",
        "ﬃ": "ffi",
        "ﬄ": "ffl",
    }
)
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def clean_chars(text: str) -> str:
    text = _CONTROL.sub("", text.translate(_CHAR_MAP))
    return re.sub(r" {2,}", " ", text).strip()


def build_vocabulary(texts: list[str]) -> Counter:
    """Count words (hyphenated ones too) that are NOT broken over a line end."""
    vocab: Counter = Counter()
    for text in texts:
        for line in text.splitlines():
            words = re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)*-?", line)
            vocab.update(w.lower() for w in words if not w.endswith("-"))
    return vocab


def join_lines(lines: list[str], vocab: Counter) -> str:
    """Join wrapped lines, deciding for each line-end hyphen whether it is a real one.

    "requir-" + "ing"  -> "requiring"   (the hyphen only marks the line break)
    "work-" + "piece"  -> "work-piece"  (this document writes it with a hyphen elsewhere)
    """
    out = ""
    for line in lines:
        left = re.search(r"([A-Za-z]+(?:-[A-Za-z]+)*)-$", out)
        right = re.match(r"[A-Za-z]+", line)
        if not out:
            out = line
        elif left and right:
            joined = (left[1] + right[0]).lower()
            hyphenated = f"{left[1]}-{right[0]}".lower()
            real_hyphen = vocab[hyphenated] > vocab[joined] or right[0][0].isupper()
            out = (out if real_hyphen else out[:-1]) + line
        elif out.endswith(("-", "/")) and not out.endswith((" -", " /")):
            out += line  # "P11.17-" + "P11.20"
        else:
            out += " " + line
    return re.sub(r" {2,}", " ", out).strip()


# ---------------------------------------------------------------- lines and page furniture


def read_lines(page: pymupdf.Page) -> list[Line]:
    lines = []
    for b_no, block in enumerate(page.get_text("dict")["blocks"]):
        for raw in block.get("lines", []):
            spans = [s for s in raw["spans"] if s["text"].strip()]
            text = clean_chars("".join(s["text"] for s in raw["spans"]))
            if not text:
                continue
            biggest = max(spans, key=lambda s: len(s["text"]))
            bold = all(re.search(r"bold|black|semibold|blk", s["font"], re.I) for s in spans)
            lines.append(Line(text, biggest["size"], bold, raw["bbox"], b_no))
    return lines


def _furniture_key(line: Line, height: float) -> tuple[str, int] | None:
    """Identity of a header/footer candidate: its text with digits masked, plus its height."""
    if line.bbox[3] / height > HEADER_BAND and line.bbox[1] / height < FOOTER_BAND:
        return None
    if not re.search(r"[A-Za-z]", line.text) and not _page_label(line.text):
        return None  # e.g. phone numbers in OSHA's office lists, which run close to the footer
    return re.sub(r"[\d ]+", "#", line.text), round(100 * line.bbox[1] / height)


def _page_label(text: str) -> str:
    """'Page 6–12' -> '6–12', '1 8' (letter-spaced) -> '18', anything else -> ''."""
    if re.fullmatch(r"\d( \d)+", text):
        text = text.replace(" ", "")
    m = PAGE_LABEL.fullmatch(text)
    return m[1] if m else ""


def find_furniture(pages: list[tuple[list[Line], float]]) -> set[tuple[str, int]]:
    """Lines with the same (digit-masked) text at the same height on two or more pages."""
    seen: Counter = Counter()
    for lines, height in pages:
        seen.update({k for ln in lines if (k := _furniture_key(ln, height))})
    return {key for key, n in seen.items() if n >= 2}


def split_furniture(
    lines: list[Line], height: float, furniture: set[tuple[str, int]]
) -> tuple[list[Line], str]:
    """Return (content lines, printed page label)."""
    content, label = [], ""
    for ln in lines:
        key = _furniture_key(ln, height)
        if key in furniture:
            # Usually the number is its own line; sometimes it trails the footer text.
            tail = re.search(r"\s([A-Z\d]{1,2}–\d{1,3})$", ln.text)
            label = label or _page_label(ln.text) or (tail[1] if tail else "")
        elif key and _page_label(ln.text):
            label = label or _page_label(ln.text)
        elif not TABLE_CONTINUES.fullmatch(ln.text):
            content.append(ln)
    return content, label


# ---------------------------------------------------------------- tables


def _inside(x: float, y: float, box) -> bool:
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def table_rows(words: list, table, vocab: Counter) -> list[list[str | None]]:
    """Cell texts by row. None = the cell is covered by a merged cell; "" = drawn but empty.

    When a row starts a new record (its first cell is its own), values merged down from the
    rows above are copied in: in CLICK's ZIPLink table each PLC model is a row, but the cable
    part number is one tall cell shared by eight models.

    Only the cell geometry comes from PyMuPDF's table finder. Its own extract() scrambles
    ligatures in these manuals ("sufficient" -> "sufcfi ient"), so the cells are filled from
    the page's ordinary words, which are read correctly.
    """
    rows = []
    above: dict[int, tuple[float, str]] = {}  # column -> (bottom edge, text) of its last cell
    for row in table.rows:
        row_middle = (row.bbox[1] + row.bbox[3]) / 2
        starts_record = row.cells[0] is not None
        cells: list[str | None] = []
        for col, box in enumerate(row.cells):
            if box is None:
                bottom, text = above.get(col, (0.0, ""))
                cells.append(text if starts_record and text and bottom > row_middle else None)
                continue
            by_line: dict[tuple[int, int], list[str]] = defaultdict(list)
            for x0, y0, x1, y1, word, block, line, _ in words:
                if _inside((x0 + x1) / 2, (y0 + y1) / 2, box):
                    by_line[block, line].append(word)
            lines = [clean_chars(" ".join(ws)) for ws in by_line.values()]
            cells.append(join_lines([ln for ln in lines if ln], vocab))
            above[col] = (box[3], cells[-1])
        rows.append(cells)
    return rows


def grid_cuts_text(words: list, table) -> bool:
    """True if the detected column borders run through lines of text, i.e. the grid is wrong.

    Counts neighbouring words of one text line that fall in different cells. Correct grids in
    this corpus have 0 or 1 (a header); the two wrong ones (GS20 pages 3-7 and 6-8) have 18 and 13.
    """
    cuts = 0
    for row in table.rows:
        previous = None  # (line id, column) of the preceding word
        for x0, y0, x1, y1, _, block, line, _ in words:
            x, y = (x0 + x1) / 2, (y0 + y1) / 2
            col = next((i for i, c in enumerate(row.cells) if c and _inside(x, y, c)), None)
            here = ((block, line), col)
            if previous and col is not None and previous[1] is not None:
                cuts += previous[0] == here[0] and previous[1] != col
            previous = here
    return cuts > 2


def trim_table(table, rows: list[list[str | None]]) -> tuple[tuple, list[list[str | None]]]:
    """Cut off prose that a frame around the page pulled into the table; return (box, rows).

    Such rows have a single filled cell. Short ones at the top are table titles and stay. A row
    whose first cell is merged from above (None) continues a record, so it always stays.
    """
    single = [r[0] is not None and sum(bool(c) for c in r) <= 1 for r in rows]
    start, end = 0, len(rows)
    while end > 0 and single[end - 1]:
        end -= 1
    for i in range(end):
        if not single[i]:
            break
        if len("".join(c or "" for c in rows[i])) > 80:
            start = i + 1
    if start >= end:
        return table.bbox, []
    boxes = [r.bbox for r in table.rows[start:end]]
    box = (table.bbox[0], min(b[1] for b in boxes), table.bbox[2], max(b[3] for b in boxes))
    return box, rows[start:end]


def is_data_table(rows: list[list[str | None]]) -> bool:
    """Reject the page frames and drawing outlines that the line-based finder also reports."""
    n_cols = max((len(r) for r in rows), default=0)
    filled = sum(bool(c) for r in rows for c in r)
    return len(rows) >= 3 and n_cols >= 2 and filled >= 6 and filled / (len(rows) * n_cols) >= 0.3


def table_blocks(rows: list[list[str | None]]) -> list[Block] | None:
    """One block per record, or None if the row grouping can't be trusted.

    A record is a row whose first cell has text, plus the rows below it whose first cell is
    merged (None). If a first cell is drawn but empty (""), the geometry doesn't say which
    record the row belongs to (CLICK's LED table centres "PWR" over three rows). Guessing could
    attach the wrong fix to a fault, so the caller keeps the PDF's own reading order instead.
    """
    rows = [r for r in rows if any(r) and not all(TABLE_CONTINUES.fullmatch(c) for c in r if c)]
    if any(r[0] == "" for r in rows):
        return None
    records: list[list[list[str]]] = []
    keys: list[str] = []
    for row in rows:
        cells = [c for c in row if c]
        if row[0] is not None or not records:
            records.append([cells])
            keys.append(" | ".join(cells[:2]) if len(cells) > 2 else "")
        else:
            records[-1].append(cells)
    # The title rows (one cell) and the first row with several cells are the table's header.
    n_header = next((i for i, rec in enumerate(records) if len(rec[0]) > 1), 0) + 1
    blocks = []
    for i, (rec, key) in enumerate(zip(records, keys)):
        text = "; ".join(" | ".join(cells) for cells in rec)
        if i < n_header:
            blocks.append(Block("table_header", text))
        else:
            blocks.append(Block("table", text, key if len(key) <= 60 else ""))
    return blocks


# ---------------------------------------------------------------- lines -> blocks


def body_size(pages: list[list[Line]]) -> float:
    """The document's most common font size, weighted by characters. Pass lines OUTSIDE tables:
    GS20 chapter 6 is mostly 8 pt fault-code tables, which would make its 10 pt text look big."""
    sizes: Counter = Counter()
    for lines in pages:
        for ln in lines:
            sizes[round(ln.size * 2) / 2] += len(ln.text)
    return sizes.most_common(1)[0][0]


def is_heading(line: Line, body: float) -> bool:
    return (
        len(line.text) <= 100
        and len(re.findall(r"[A-Za-z]", line.text)) >= 3
        and not LIST_MARKER.match(line.text + " ")
        and not line.text.endswith((".", ",", ";"))
        and (line.size >= body + 2.5 or (line.bold and line.size >= body - 0.1))
    )


def is_figure_label(group: list[Line], body: float) -> bool:
    """A PDF text block made only of short, small fragments: a callout inside a drawing.

    The 0.85 matters: at "anything below body size" this deleted OSHA 3071's phone directory.
    """
    return all(
        ln.size < 0.85 * body and len(ln.text.split()) <= 3 and ln.text[-1] not in ".?"
        for ln in group
    )


def build_blocks(
    lines: list[Line], body: float, vocab: Counter, figures: bool = True
) -> tuple[list[Block], list[str]]:
    """Group lines into headings, list items and paragraphs; set figure labels aside.

    figures=False keeps every line: used inside tables, where "N/A" is data, not a callout.
    """
    groups: dict[int, list[Line]] = defaultdict(list)
    for ln in lines:
        groups[ln.block].append(ln)

    blocks: list[Block] = []
    labels: list[str] = []
    kind, buffer = "", []
    heading_size = 0.0

    def flush() -> None:
        nonlocal buffer
        if buffer:
            blocks.append(Block(kind, join_lines(buffer, vocab)))
            buffer = []

    for group in groups.values():
        if figures and is_figure_label(group, body):
            labels.extend(ln.text for ln in group)
            continue
        bullet_pending = False
        for i, ln in enumerate(group):
            text = ln.text
            # OSHA 3138 draws its bullets with a symbol font that extracts as a lone "I". Only
            # before a phrase, though: in CLICK's "I = V / R" the I is the current.
            before_phrase = i + 1 < len(group) and len(group[i + 1].text.split()) >= 2
            if text in {"•", "☑"} or (text == "I" and before_phrase):
                bullet_pending = True
                continue
            if bullet_pending:
                text, bullet_pending = f"• {text}", False

            if is_heading(ln, body):
                new = "heading"
            elif LIST_MARKER.match(text):
                new = "list"
            else:
                new = "text"

            if new == "heading":
                starts_new = kind != "heading" or abs(ln.size - heading_size) > 0.3
                heading_size = ln.size
            elif new == "list":
                starts_new = True
            else:
                # An unmarked line continues the open paragraph or list item, unless this is a
                # new PDF text block and the text so far looks finished.
                finished = not buffer or bool(SENTENCE_END.search(buffer[-1]))
                fresh_start = i == 0 and (finished or not re.match(r"[a-z(]", text))
                starts_new = kind == "heading" or not buffer or fresh_start
            if starts_new:
                flush()
                kind = new
            buffer.append(text)
    flush()
    return blocks, labels


# ---------------------------------------------------------------- whole documents


def is_contents_page(lines: list[Line]) -> bool:
    """Dot leaders, or (OSHA 3170) page numbers in a separate column."""
    if sum(bool(DOT_LEADER.search(ln.text)) for ln in lines) >= 5:
        return True
    numbers = [int(ln.text) for ln in lines if re.fullmatch(r"\d{1,2}", ln.text)]
    titled = any(re.fullmatch(r"Contents|List of (Tables|Figures)", ln.text) for ln in lines)
    return len(numbers) >= 10 and (titled or numbers == sorted(numbers))


def find_data_tables(
    page: pymupdf.Page, lines: list[Line], vocab: Counter
) -> list[tuple[tuple, list[Block] | None]]:
    """(bounding box, record blocks) for each real table; None if its grid can't be trusted."""
    # use_layout=False: detect tables from the drawn rules only. The default also runs a neural
    # layout model (~2.7 s per page on this laptop) that adds nothing for fully ruled tables.
    found = page.find_tables(use_layout=False).tables
    if not found:
        return []
    words = [  # only words of the content lines, so headers/footers can't leak into a cell
        w
        for w in page.get_text("words")
        if any(_inside((w[0] + w[2]) / 2, (w[1] + w[3]) / 2, ln.bbox) for ln in lines)
    ]
    tables = []
    for table in found:
        box, rows = trim_table(table, table_rows(words, table, vocab))
        if is_data_table(rows):
            tables.append((box, None if grid_cuts_text(words, table) else table_blocks(rows)))
    return tables


def _table_at(line: Line, tables: list[tuple[tuple, list[Block] | None]]) -> int | None:
    x, y = (line.bbox[0] + line.bbox[2]) / 2, (line.bbox[1] + line.bbox[3]) / 2
    return next((i for i, (box, _) in enumerate(tables) if _inside(x, y, box)), None)


def parse_page(
    lines: list[Line], tables: list[tuple[tuple, list[Block] | None]], body: float, vocab: Counter
) -> tuple[list[Block], list[str]]:
    """Turn one page's content lines into blocks, with tables placed in reading order."""
    blocks: list[Block] = []
    labels: list[str] = []
    pending: list[Line] = []
    emitted: set[int] = set()

    def flush_pending() -> None:
        new_blocks, new_labels = build_blocks(pending, body, vocab)
        blocks.extend(new_blocks)
        labels.extend(new_labels)
        pending.clear()

    for ln in lines:
        hit = _table_at(ln, tables)
        if hit is None:
            pending.append(ln)
        elif hit not in emitted:  # the first line inside a table marks its place on the page
            emitted.add(hit)
            flush_pending()
            records = tables[hit][1]
            if records is None:  # fall back to the PDF's own reading order
                inside = [x for x in lines if _table_at(x, tables) == hit]
                records, _ = build_blocks(inside, body, vocab, figures=False)
            blocks.extend(records)
    flush_pending()
    return blocks, labels


def parse_pdf(path: Path, doc_id: str, title: str) -> list[Page]:
    with pymupdf.open(path) as doc:
        raw = [(read_lines(p), p.rect.height) for p in doc]
        furniture = find_furniture(raw)
        split = [split_furniture(lines, height, furniture) for lines, height in raw]
        vocab = build_vocabulary(["\n".join(ln.text for ln in lines) for lines, _ in split])
        tables = [find_data_tables(p, lines, vocab) for p, (lines, _) in zip(doc, split)]
        body = body_size(
            [[ln for ln in lines if _table_at(ln, tb) is None] for (lines, _), tb in zip(split, tables)]
        )

        pages = []
        for i, (lines, label) in enumerate(split):
            page = Page(doc_id, title, i + 1, label, [])
            if is_contents_page(lines):
                page.skipped = "table of contents"
            else:
                page.blocks, page.figure_labels = parse_page(lines, tables[i], body, vocab)
                if not page.blocks:
                    page.skipped = "no text"
            pages.append(page)
    return pages


def save_pages(pages: list[Page], path: Path = PAGES_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for p in pages:
            f.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")


def load_pages(path: Path = PAGES_FILE) -> list[Page]:
    pages = []
    with path.open(encoding="utf-8") as f:
        for row in map(json.loads, f):
            row["blocks"] = [Block(**b) for b in row["blocks"]]
            pages.append(Page(**row))
    return pages


def main() -> None:
    sources = yaml.safe_load(SOURCES.read_text(encoding="utf-8"))["sources"]
    everything: list[Page] = []
    print(f"{'document':<11}{'pages':>6}{'labelled':>9}{'skipped':>8}{'blocks':>7}{'tables':>7}{'chars':>8}")
    for s in sources:
        pages = parse_pdf(RAW_DIR / s["filename"], s["id"], s["title"])
        blocks = [b for p in pages for b in p.blocks]
        print(
            f"{s['id']:<11}{len(pages):>6}{sum(bool(p.label) for p in pages):>9}"
            f"{sum(bool(p.skipped) for p in pages):>8}{len(blocks):>7}"
            f"{sum(b.kind.startswith('table') for b in blocks):>7}{sum(len(b.text) for b in blocks):>8}"
        )
        everything += pages
    save_pages(everything)
    print(f"\n{len(everything)} pages -> {PAGES_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

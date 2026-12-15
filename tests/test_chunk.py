import pytest

from rag.chunk import chunk_document
from rag.ingest import Block, Page


def words(text):
    return len(text.split())


def doc(*pages):
    return [
        Page("doc", "Doc", i, f"{i + 10}", list(blocks)) for i, blocks in enumerate(pages, start=1)
    ]


def chunk(pages, size, overlap=0):
    return chunk_document(pages, size + 2, overlap, count=words)  # +2: [CLS] and [SEP]


STEPS = [Block("list", f"{i}) do the thing number {i}.") for i in range(1, 9)]  # 6 words each


def test_no_chunk_exceeds_the_limit_and_no_text_is_lost():
    long = Block("text", " ".join(f"w{i}" for i in range(100)))
    chunks = chunk(doc([long, *STEPS]), size=20)
    assert all(words(c.text) <= 20 and c.tokens == words(c.text) for c in chunks)
    assert " ".join(c.text for c in chunks).split() == [
        w for b in [long, *STEPS] for w in b.text.split()
    ]


def test_steps_are_never_cut_in_half():
    for c in chunk(doc(STEPS), size=15):
        assert all(ln in {b.text for b in STEPS} for ln in c.text.splitlines())


def test_overlap_repeats_whole_units():
    first, second, *_ = chunk(doc(STEPS), size=18, overlap=6)
    assert first.text.splitlines()[-1] == second.text.splitlines()[0]


def test_spans_point_to_the_right_page():
    c = chunk(doc([STEPS[0]], [STEPS[1]]), size=50)[0]
    assert c.pages == [1, 2] and c.labels == ["11", "12"]
    assert [(p, c.text[a:b]) for p, a, b in c.spans] == [(1, STEPS[0].text), (2, STEPS[1].text)]


def test_heading_moves_to_the_chunk_it_introduces():
    chunks = chunk(doc([*STEPS[:2], Block("heading", "Restart"), *STEPS[2:4]]), size=16)
    assert not chunks[0].text.endswith("Restart")
    assert chunks[1].text.startswith("Restart") and chunks[1].section == "Restart"


def test_split_table_record_repeats_its_key():
    text = "ocA | 1 | " + " ".join(f"{i}) Check part number {i}." for i in range(1, 9))
    chunks = chunk(doc([Block("table", text, key="ocA | 1")]), size=20)
    assert len(chunks) > 1
    assert all(c.text.startswith("ocA | 1") and words(c.text) <= 20 for c in chunks)


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk(doc(STEPS), size=10, overlap=10)


def test_headings_alone_do_not_become_a_chunk():
    header = Block("table_header", "Code | Meaning | Fix")  # 5 words
    record = Block("table", " ".join(f"w{i}" for i in range(18)), key="w0")  # fits only alone
    chunks = chunk(doc([record, header, record]), size=20)
    assert [c.text for c in chunks] == [record.text, record.text]

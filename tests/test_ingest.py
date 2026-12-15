from collections import Counter

import pytest

from rag.ingest import (
    RAW_DIR,
    Line,
    build_blocks,
    build_vocabulary,
    clean_chars,
    find_furniture,
    is_contents_page,
    is_data_table,
    join_lines,
    parse_pdf,
    split_furniture,
    table_blocks,
)


def line(text, y=100.0, size=10.0, bold=False, block=0):
    return Line(text, size, bold, (50, y, 300, y + size), block)


def test_clean_chars_fixes_ligatures_soft_hyphens_and_spaces():
    assert clean_chars("suf\ufb01cient  v\u00adiew\t\x08ok") == "sufficient view ok"


def test_join_lines_uses_the_documents_own_spelling():
    vocab = build_vocabulary(["the work-piece is held", "requiring a guard"])
    assert join_lines(["requir-", "ing"], vocab) == "requiring"
    assert join_lines(["the work-", "piece"], vocab) == "the work-piece"
    assert join_lines(["P11.17-", "P11.20"], Counter()) == "P11.17-P11.20"


def test_header_and_footer_removed_and_printed_label_kept():
    height = 1000
    pages = [
        ([line("Chapter 6", 30), line("Body text", 500), line(f"Page 6–{n}", 950)], height)
        for n in (1, 2, 3)
    ]
    content, label = split_furniture(*pages[1], find_furniture(pages))
    assert [ln.text for ln in content] == ["Body text"]
    assert label == "6–2"


def test_letter_spaced_page_number():
    pages = [([line("1 8", 950)], 1000), ([line("1 9", 950)], 1000)]
    assert split_furniture(*pages[0], find_furniture(pages)) == ([], "18")


def test_phone_numbers_near_the_footer_are_content():
    pages = [([line("(316) 269–6644", 925)], 1000), ([line("(502) 227–7024", 925)], 1000)]
    content, _ = split_furniture(*pages[0], find_furniture(pages))
    assert len(content) == 1


def test_contents_pages():
    assert is_contents_page([line(f"Topic {i} ........ {i}") for i in range(6)])
    assert not is_contents_page([line(f"{i}. Do step {i}.") for i in range(12)])


def test_blocks_keep_steps_separate_and_join_wrapped_lines():
    lines = [
        line("Shutdown", bold=True, block=0),
        line("1) Turn the", block=1),
        line("switch off.", block=1),
        line("2) Apply the lock.", block=1),
        line("24V", size=7, block=2),
    ]
    blocks, labels = build_blocks(lines, 10, Counter())
    assert [(b.kind, b.text) for b in blocks] == [
        ("heading", "Shutdown"),
        ("list", "1) Turn the switch off."),
        ("list", "2) Apply the lock."),
    ]
    assert labels == ["24V"]


def test_symbol_font_bullet_becomes_a_bullet():
    blocks, _ = build_blocks([line("I"), line("Isolating the space;")], 10, Counter())
    assert blocks[0].text == "• Isolating the space;"


def test_current_symbol_in_a_formula_is_not_a_bullet():
    blocks, _ = build_blocks([line("I"), line("="), line("V")], 10, Counter())
    assert blocks[0].text == "I = V"


def test_table_records_group_merged_rows():
    rows = [
        ["Error Codes", None, None],
        ["Code", "Name", "Fix"],
        ["105", "Project file", "Download it."],
        [None, None, "Download it again."],
        ["106", "Firmware", "Update it."],
    ]
    blocks = table_blocks(rows)
    assert [b.kind for b in blocks] == ["table_header", "table_header", "table", "table"]
    assert blocks[2].text == "105 | Project file | Download it.; Download it again."
    assert blocks[2].key == "105 | Project file"


def test_table_with_ambiguous_first_column_is_not_grouped():
    assert table_blocks([["LED", "Status"], ["", "On"], ["PWR", "Blinking"], ["", "Off"]]) is None


def test_page_frames_are_not_data_tables():
    assert not is_data_table([["a whole page of prose", None], [None, None], [None, None]])


# ------------------------------------------------ the real PDFs (skipped in a fresh clone)

needs_corpus = pytest.mark.skipif(not any(RAW_DIR.glob("*.pdf")), reason="corpus not downloaded")


@needs_corpus
def test_lockout_procedure_is_parsed_in_order():
    page = parse_pdf(RAW_DIR / "osha3120_lockout_tagout.pdf", "osha3120", "")[13]
    steps = [b.text for b in page.blocks if b.kind == "list"]
    assert (page.page, page.label) == (14, "8")
    assert [s[:3] for s in steps] == ["(1)", "(2)", "(3)", "(4)", "(5)", "(6)"]
    assert steps[3] == "(4) Apply the lockout or tagout device(s) to the energy-isolating device(s);"


@needs_corpus
def test_corrective_actions_in_merged_rows_survive():
    # Regression: the last rows of this table were once trimmed away as "prose".
    page = parse_pdf(RAW_DIR / "click_plc_ch6_troubleshooting.pdf", "click_ch6", "")[5]
    record = next(b.text for b in page.blocks if b.text.startswith("The LED indicator is on"))
    assert record.endswith("If the X bit is off, replace the input module.")

"""The metrics are checked on cases small enough to work out by hand."""

import pytest

from rag.chunk import Chunk
from rag.deviation import score
from rag.evaluate import percentile, rate, retrieval_scores, summarize
from rag.judge import missing_numbers, quote_found, split_claims


def chunk(text, page, doc="m", cid="c"):
    return Chunk(cid, doc, "Manual", "", text, 5, [page], [""], [[page, 0, len(text)]])


TWO_PARTS = [
    {"part": 1, "doc_id": "m", "page": 1, "quote": "wait “ten” minutes"},
    {"part": 1, "doc_id": "m", "page": 7, "quote": "ten minutes later"},  # alternative for part 1
    {"part": 2, "doc_id": "m", "page": 2, "quote": "wear gloves"},
]


def test_retrieval_scores_by_hand():
    results = [
        chunk("other text on the right page", 1),
        chunk('Wait "ten" minutes first', 1),
        chunk("wear gloves", 2),
    ]
    s = retrieval_scores(results, TWO_PARTS)
    assert (s["hit@1"], s["page@1"]) == (0, 1)  # right page, wrong passage
    assert (s["hit@3"], s["all@1"], s["all@3"]) == (1, 0, 1)
    assert s["rr"] == 0.5


def test_alternative_page_counts_and_other_document_does_not():
    assert retrieval_scores([chunk("ten minutes later", 7)], TWO_PARTS)["hit@1"] == 1
    assert retrieval_scores([chunk("wear gloves", 2, doc="x")], TWO_PARTS)["page@10"] == 0


def test_a_claim_is_everything_up_to_its_citation():
    text = (
        "1. Shut down. Use the stop button [1].\n2. Lock it [2], tag it [1][3]. Then wait.\n\n"
        "Before you start:\nThe sources do not specify the torque."
    )
    assert [(c.text, c.cited) for c in split_claims(text)] == [
        ("Shut down. Use the stop button", [1]), ("Lock it", [2]), ("tag it", [1, 3]),
        ("Then wait.", []),
    ]  # fmt: skip


def test_only_a_fragment_comes_with_its_whole_line():
    claims = split_claims("Lock the switch [1].\nThe attendant must stay outside [1], and call rescue [2].")
    assert [c.line for c in claims] == [
        "", "", "The attendant must stay outside, and call rescue."
    ]  # fmt: skip


def test_rate_interval_and_percentile():
    r = rate([True] * 8 + [False] * 2)
    assert r["value"] == 0.8 and r["ci95"] == [0.49, 0.943]  # Wilson, checked by hand
    assert rate([])["value"] is None
    assert percentile([4, 1, 3, 2], 50) == 2 and percentile(list(range(1, 101)), 95) == 95


PRICES = {"reference": "x", "models": {"x": {"input": 1.0, "output": 2.0}}}


def row(qid, refusal="", page=1):
    return dict(id=qid, refusal=refusal, citations=[dict(n=1, doc_id="m", page=page)],
                retrieved=["c"], retrieval_seconds=0.5, llm_seconds=1.5, prompt_tokens=1000,
                output_tokens=100, cut_off=False)  # fmt: skip


def test_refusing_everything_does_not_look_good():
    evidence = [{"part": 1, "doc_id": "m", "page": 1, "quote": "wear gloves"}]
    qs = [
        dict(id="a", type="fact", author="owner", evidence=evidence),
        dict(id="b", type="fact", author="owner", evidence=evidence),
        dict(id="c", type="unanswerable", author="owner", evidence=[]),
    ]
    verdicts = [
        dict(id="a", check=c, ok=ok)
        for c, ok in [("key_point", True), ("key_point", False), ("consistent", True),
                      ("cited", False), ("faithful", True)]
    ]  # fmt: skip
    rows = [row("a"), row("b", "not_in_sources"), row("c", "low_score")]
    s = summarize(qs, rows, verdicts, {"c": chunk("wear gloves", 1)}, PRICES)
    g = s["generation"]
    assert g["correct"]["value"] == 0 and g["completeness"] == 0.25  # (1/2 + 0 for the refusal) / 2
    assert (g["citation_accuracy"]["value"], g["faithful_claims"]["value"]) == (0, 1)
    assert s["refusals"]["refused_unanswerable"]["value"] == 1
    assert s["refusals"]["wrongly_refused"]["value"] == 0.5
    assert s["cost"]["usd_per_1000_queries"] == 1.2


def flags(*items):
    return [{"type": t, "steps": list(s)} for t, s in items]


@pytest.mark.parametrize(
    "found, expected, kind, tp_fp_fn",
    [
        (flags(("skipped", [2, 5])), flags(("skipped", [5]), ("skipped", [2])), "skipped", (2, 0, 0)),
        (flags(("merged", [3, 2])), flags(("merged", [2, 3])), "merged", (1, 0, 0)),
        (flags(("merged", [2, 3, 4])), flags(("merged", [2, 3])), "merged", (0, 1, 1)),
        (flags(("reordered", [3])), flags(("reordered", [3, 4])), "reordered", (1, 0, 0)),
        (flags(("reordered", [3]), ("reordered", [4])), flags(("reordered", [3, 4])), "reordered", (1, 0, 0)),
        (flags(("reordered", [1, 3])), flags(("reordered", [3])), "reordered", (0, 1, 1)),
        (flags(("skipped", [1])), [], "all", (0, 1, 0)),
    ],
)  # fmt: skip
def test_deviation_scoring(found, expected, kind, tp_fp_fn):
    c = score([(found, expected)])[kind]
    assert (c["tp"], c["fp"], c["fn"]) == tp_fp_fn


def test_judge_quotes_must_come_from_the_source():
    source = "ocA | 1 | Corrective Actions\n16) In the case of hardware failure, check for short circuits."
    assert quote_found("In the case of hardware failure check for short circuits", source)
    assert not quote_found("The first thing to check is for short circuits", source)
    assert not quote_found("none", source)


def test_numbers_in_a_claim_must_be_in_the_source():
    source = "Keep 10,000 volt lines 3.0 ft away, wait two minutes, and set P00.02."
    assert missing_numbers("Wait 2 minutes near 10000 V; keep 3 ft away (P00.02)", source) == []
    assert missing_numbers("Wait 7 minutes", source) == ["7"]

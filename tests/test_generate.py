"""Citations and refusals, with a fake retriever and a fake LLM: no models needed."""

import pytest

from rag.chunk import Chunk
from rag.generate import REFUSAL, answer, make_prompt, make_sources, resolve_citations
from rag.llm import Completion, LLMConfig, PromptTruncated, check_not_truncated
from rag.retrieve import Hit

# "Step one." is on PDF page 14 (printed 8), "Step two." on page 15 (printed 9).
TWO_PAGES = Chunk(
    "d:256:0000", "d", "Doc", "Steps", "Step one.\nStep two.", 6, [14, 15], ["8", "9"],
    [[14, 0, 9], [15, 10, 19]],
)  # fmt: skip
ONE_PAGE = Chunk("d:256:0001", "d", "Doc", "", "Wear gloves.", 4, [20], [""], [[20, 0, 12]])


class FakeRetriever:
    def __init__(self, score=0.8):
        self.hits = [Hit(TWO_PAGES, score), Hit(ONE_PAGE, score - 0.1)]

    def search(self, question, k):
        return self.hits[:k]


class FakeLLM:
    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def chat(self, system, user):
        self.calls += 1
        return Completion(self.reply, 100, 10, 0.1, "stop")


def ask(reply, **kwargs):
    return answer("How?", FakeRetriever(**kwargs), FakeLLM(reply))


def test_a_chunk_over_two_pages_becomes_two_citable_sources():
    sources = make_sources([Hit(TWO_PAGES, 0.8), Hit(ONE_PAGE, 0.7)])
    assert [(s.number, s.page, s.label, s.text) for s in sources] == [
        (1, 14, "8", "Step one."),
        (2, 15, "9", "Step two."),
        (3, 20, "", "Wear gloves."),
    ]
    assert sources[0].where() == "Doc, p. 8 (PDF p. 14)"
    assert sources[2].where() == "Doc, PDF p. 20"
    prompt = make_prompt("How?", sources)
    assert "[2] Doc\nStep two." in prompt and prompt.endswith("QUESTION: How?")


def test_cited_numbers_become_pages():
    a = ask("Do step two [2]. Wear gloves [3][2].")
    assert a.refusal == "" and [s.page for s in a.citations] == [15, 20]


def test_citations_to_missing_sources_are_removed():
    text, used, invalid = resolve_citations(
        "A [1, 9]. B [7].", make_sources([Hit(TWO_PAGES, 0.8)])
    )
    assert text == "A [1]. B." and [s.number for s in used] == [1] and invalid == [9, 7]


def test_refuses_without_calling_the_llm_when_nothing_is_close():
    llm = FakeLLM("Anything [1].")
    a = answer("How?", FakeRetriever(score=0.4), llm)
    assert (a.refusal, a.text, llm.calls) == ("low_score", REFUSAL, 0)


@pytest.mark.parametrize(
    "reply",
    [
        "NOT_FOUND",
        "The sources do not specify the minimum safe distance for a two-hand control. [1]",
        "The provided sources do not mention a price [1][2].",
    ],
)
def test_refuses_when_the_llm_finds_no_answer(reply):
    a = ask(reply)
    assert (a.refusal, a.text, a.citations) == ("not_in_sources", REFUSAL, [])


@pytest.mark.parametrize(
    "reply",
    [
        "The sources do not give a price. The terminals stop the output [1].",
        "The terminals stop the output [1]. The sources do not give a price [1].",
    ],
)
def test_a_partial_answer_is_not_a_refusal(reply):
    assert ask(reply).refusal == ""


def test_a_stray_not_found_after_a_cited_answer_is_removed():
    a = ask("Do step one [1]. NOT_FOUND")
    assert (a.refusal, a.text) == ("", "Do step one [1].")


@pytest.mark.parametrize("reply", ["Just do it.", "Just do it [12].", ""])
def test_an_answer_without_a_valid_citation_is_withheld(reply):
    a = ask(reply)
    assert (a.refusal, a.text) == ("uncited", REFUSAL)
    assert a.completion.text == reply  # kept, so it can be inspected


def test_silent_truncation_is_detected():
    check_not_truncated("word " * 1000, 1000)
    with pytest.raises(PromptTruncated):
        check_not_truncated("word " * 1000, 450)


def test_api_key_never_shows_in_a_printed_config():
    assert "s3cret" not in repr(LLMConfig("http://x", "m", "s3cret", ""))


def test_a_prose_refusal_ending_in_not_found_is_the_models_own_refusal():
    a = ask("The sources do not contain information about this, or how to do it. NOT_FOUND")
    assert a.refusal == "not_in_sources"


def test_citations_in_other_brackets_are_understood():
    a = ask("Do step two【2】. Wear gloves 【3†source】【2】.")
    assert (a.refusal, a.text) == ("", "Do step two[2]. Wear gloves [3][2].")
    assert [x.page for x in a.citations] == [15, 20]

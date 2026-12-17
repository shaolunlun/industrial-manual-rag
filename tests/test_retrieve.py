"""BM25, rank fusion and reranking, on cases small enough to check by hand."""

import pytest

from rag import retrieve
from rag.chunk import Chunk, save_chunks
from rag.compare import mcnemar, search_setups
from rag.retrieve import BM25Retriever, Hit, HybridRetriever, Reranker, words


def chunk(text):
    return Chunk(text, "d", "D", "", text, 3, [1], [""], [[1, 0, len(text)]])


class Fixed:
    """Always returns the given chunks in the given order."""

    def __init__(self, *texts):
        self.chunks = [chunk(t) for t in texts]

    def search(self, question, k=5):
        return [Hit(c, 1.0) for c in self.chunks[:k]]


def test_codes_stay_whole_and_compounds_also_match_their_parts():
    assert words("What is P09.02?") == ["p09.02", "p09", "02"]
    assert words("lock-out devices") == ["lock-out", "lock", "out", "devices"]


def test_bm25_finds_the_exact_code_and_leaves_out_chunks_without_a_match(tmp_path, monkeypatch):
    path = tmp_path / "chunks.jsonl"
    texts = ["fault ocA overcurrent", "fault ocd overcurrent", "wear gloves", "use a guard", "lock it"]
    save_chunks([chunk(t) for t in texts], path)
    monkeypatch.setattr(retrieve, "chunks_path", lambda size, overlap: path)
    hits = BM25Retriever().search("What does fault ocA mean?", k=10)
    assert [h.chunk.text for h in hits] == texts[:2]


def test_fusion_prefers_a_chunk_that_both_lists_found():
    hits = HybridRetriever([Fixed("a", "b"), Fixed("c", "b")]).search("?", k=3)
    assert [h.chunk.text for h in hits] == ["b", "a", "c"]
    assert hits[0].score == pytest.approx(2 / 62) and hits[1].score == pytest.approx(1 / 61)


def test_reranker_looks_past_k_but_only_at_the_first_results(monkeypatch):
    class LongestFirst:
        def predict(self, pairs, show_progress_bar):
            return [len(text) for _, text in pairs]

    monkeypatch.setattr(retrieve, "_cross_encoder", lambda name: LongestFirst())
    first = Fixed("a", "bb", "ccc", "dddd")
    assert [h.chunk.text for h in Reranker(first, "m", depth=3).search("?", k=1)] == ["ccc"]


def test_mcnemar_by_hand():
    won_6, lost_0 = [True] * 6 + [False] * 4, [False] * 10
    assert mcnemar(won_6, lost_0) == (6, 0, pytest.approx(2 / 64))
    assert mcnemar(lost_0, lost_0) == (0, 0, 1.0)


def test_there_are_30_setups_with_different_names():
    assert len({s["name"] for s in search_setups()}) == 30

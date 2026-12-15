import numpy as np
import pytest

from rag import embed
from rag.chunk import Chunk, save_chunks
from rag.retrieve import DenseRetriever

VECTORS = {"pump": [1, 0], "valve": [0, 1], "query: pump?": [0.9, 0.1]}


@pytest.fixture
def small_index(tmp_path, monkeypatch):
    """Two chunks and a toy embedding model, so no download is needed."""
    path = tmp_path / "chunks.jsonl"
    chunks = [Chunk(t, "d", "D", "", t, 1, [1], [""], [[1, 0, len(t)]]) for t in ("valve", "pump")]
    save_chunks(chunks, path)
    monkeypatch.setattr(embed, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(embed, "chunks_path", lambda size, overlap: path)
    monkeypatch.setattr(embed, "QUERY_PREFIX", {"toy": "query: "})
    monkeypatch.setattr(
        embed, "embed_passages", lambda texts, model: np.array([VECTORS[t] for t in texts], "f4")
    )
    embed.build_index(256, 32, "toy")
    return path


def test_search_returns_the_matching_chunk_first_and_never_pads(small_index):
    hits = DenseRetriever(256, 32, "toy").search("pump?", k=5)
    assert [h.chunk.text for h in hits] == ["pump", "valve"]
    assert hits[0].score == pytest.approx(0.9)


def test_index_refuses_to_load_when_the_chunks_changed(small_index):
    small_index.write_text(small_index.read_text() + "\n")
    with pytest.raises(RuntimeError, match="changed after the index was built"):
        embed.load_index(256, 32, "toy")


def test_missing_index_says_how_to_build_it(small_index):
    with pytest.raises(FileNotFoundError, match="rag.embed --size 128"):
        embed.load_index(128, 32, "other")

"""Retrieval: question -> the k most similar chunks, best first.

Baseline = dense (embedding) search only. BM25, hybrid and reranking come in the ablation phase,
each as another class with the same search() method.
"""

from __future__ import annotations

from dataclasses import dataclass

from rag.chunk import Chunk
from rag.embed import DEFAULT_MODEL, embed_query, load_index


@dataclass
class Hit:
    chunk: Chunk
    score: float  # cosine similarity


class DenseRetriever:
    def __init__(self, size: int = 256, overlap: int = 32, model: str = DEFAULT_MODEL):
        self.model = model
        self.index, self.chunks = load_index(size, overlap, model)

    def search(self, question: str, k: int = 5) -> list[Hit]:
        scores, rows = self.index.search(embed_query(question, self.model)[None, :], k)
        # FAISS pads with row -1 when the index holds fewer than k vectors.
        return [Hit(self.chunks[r], float(s)) for s, r in zip(scores[0], rows[0]) if r >= 0]

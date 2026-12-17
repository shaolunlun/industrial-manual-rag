"""Retrieval: question -> the k best chunks, best first.

Every retriever has `chunks` and search(question, k), so they can be swapped and combined:
  DenseRetriever   compares meanings (embeddings); finds "switch off" for "shut down"
  BM25Retriever    compares words; finds exact codes such as "P09.02" or "ocA"
  HybridRetriever  merges the two rankings
  Reranker         takes the first 30 results of any of them and sorts them again with a slower,
                   more careful model

Scores of different retrievers are on different scales, so they only rank results within one.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from rag.chunk import Chunk, chunks_path, load_chunks
from rag.embed import DEFAULT_MODEL, embed_query, load_index

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


@dataclass
class Hit:
    chunk: Chunk
    score: float  # cosine, BM25, fused or reranker score, depending on the retriever


class Retriever(Protocol):
    chunks: list[Chunk]

    def search(self, question: str, k: int = 5) -> list[Hit]: ...


class DenseRetriever:
    def __init__(self, size: int = 256, overlap: int = 32, model: str = DEFAULT_MODEL):
        self.model = model
        self.index, self.chunks = load_index(size, overlap, model)

    def search(self, question: str, k: int = 5) -> list[Hit]:
        scores, rows = self.index.search(embed_query(question, self.model)[None, :], k)
        # FAISS pads with row -1 when the index holds fewer than k vectors.
        return [Hit(self.chunks[r], float(s)) for s, r in zip(scores[0], rows[0]) if r >= 0]


# ---------------------------------------------------------------- keywords

# Question words are rare in manuals, and BM25 gives rare words a high weight: without this list,
# "what" and "does" would count for more than the subject of the question.
STOPWORDS = frozenset(
    "a an and are as at be been but by can could did do does for from had has have how i if in is "
    "it its me my of on or our shall should so that the their them then there these they this "
    "those to was we were what when where which who why will with would you your".split()
)
_WORD = re.compile(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*")


def words(text: str) -> list[str]:
    """Lower-case words without stopwords. "P09.02" and "lock-out" are kept whole, and their
    parts are added, so "lock-out" also matches "lock out"."""
    out = []
    for word in _WORD.findall(text.lower()):
        parts = re.split(r"[.\-/]", word)
        out += [word, *parts] if len(parts) > 1 else [word]
    return [w for w in out if w not in STOPWORDS]


class BM25Retriever:
    """Standard BM25 with the library's default constants (k1 = 1.5, b = 0.75), not tuned."""

    def __init__(self, size: int = 256, overlap: int = 32):
        self.chunks = load_chunks(chunks_path(size, overlap))
        self.bm25 = BM25Okapi([words(c.text) for c in self.chunks])

    def search(self, question: str, k: int = 5) -> list[Hit]:
        scores = self.bm25.get_scores(words(question))
        order = np.argsort(-scores, kind="stable")[:k]  # stable: ties keep document order
        return [Hit(self.chunks[i], float(scores[i])) for i in order if scores[i] > 0]


# ---------------------------------------------------------------- combinations


class HybridRetriever:
    """Reciprocal rank fusion: a chunk scores 1 / (60 + rank) in each list, and the scores add up.

    It uses ranks because cosine and BM25 scores can't be added: their scales differ. 60 is the
    constant from the original paper (Cormack et al., 2009). A weighted sum of scores would need a
    weight tuned on our few questions.
    """

    def __init__(self, retrievers: list[Retriever], depth: int = 50, constant: int = 60):
        self.retrievers, self.depth, self.constant = retrievers, depth, constant
        self.chunks = retrievers[0].chunks

    def search(self, question: str, k: int = 5) -> list[Hit]:
        fused: dict[str, Hit] = {}
        for retriever in self.retrievers:
            for rank, hit in enumerate(retriever.search(question, self.depth), 1):
                entry = fused.setdefault(hit.chunk.id, Hit(hit.chunk, 0.0))
                entry.score += 1 / (self.constant + rank)
        return sorted(fused.values(), key=lambda h: -h.score)[:k]


@lru_cache(maxsize=1)
def _cross_encoder(name: str):
    from sentence_transformers import CrossEncoder  # slow import: only when needed

    # device="cpu": the 6 GB GPU is kept for the LLM
    try:
        return CrossEncoder(name, device="cpu", max_length=512, local_files_only=True)
    except OSError:  # first run on this machine
        return CrossEncoder(name, device="cpu", max_length=512)


class Reranker:
    """Sorts the first results again with a cross-encoder.

    An embedding model reads question and chunk separately; a cross-encoder reads them together,
    which is more accurate but must run once per chunk. So it only sees the first `depth` results,
    and it can't bring back a chunk that the first search missed. It reads 512 tokens in total, so
    the end of a 512-token chunk is cut off by the length of the question.
    """

    def __init__(self, first: Retriever, model: str, depth: int = 30):
        self.first, self.model, self.depth = first, model, depth
        self.chunks = first.chunks

    def search(self, question: str, k: int = 5) -> list[Hit]:
        return self.sort(question, self.first.search(question, max(k, self.depth)))[:k]

    def sort(self, question: str, hits: list[Hit]) -> list[Hit]:
        if not hits:
            return []
        scores = _cross_encoder(self.model).predict(
            [(question, h.chunk.text) for h in hits], show_progress_bar=False
        )
        ranked = [Hit(h.chunk, float(s)) for h, s in zip(hits, scores, strict=True)]
        return sorted(ranked, key=lambda h: -h.score)


def make_retriever(config: dict) -> Retriever:
    """Build the retriever that an experiment config describes."""
    kind, size, overlap = config["retriever"], config["chunk_size"], config["chunk_overlap"]
    if kind not in ("dense", "bm25", "hybrid"):
        raise ValueError(f"unknown retriever {kind!r}")
    parts: list[Retriever] = []
    if kind != "bm25":
        parts.append(DenseRetriever(size, overlap, config["embedding_model"]))
    if kind != "dense":
        parts.append(BM25Retriever(size, overlap))
    retriever = HybridRetriever(parts) if kind == "hybrid" else parts[0]
    if reranker := config.get("reranker"):
        retriever = Reranker(retriever, reranker)
    return retriever

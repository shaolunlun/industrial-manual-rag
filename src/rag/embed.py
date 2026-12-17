"""Embedding: chunks -> vectors -> a FAISS index on disk.

    uv run python -m rag.embed                          # index the baseline chunks (256/32)
    uv run python -m rag.embed --size 512 --overlap 64  # another chunk setting

The index is IndexFlatIP: it compares the query with every vector (exact search). Vectors are
normalised to length 1, so the inner product it computes IS the cosine similarity. With about a
thousand vectors, approximate search (HNSW, IVF) would add error and settings to explain without
saving any noticeable time.

FAISS stores vectors only. Row i of the index is line i of the chunk file, so meta.json records
the chunk file's hash: if the chunks are rebuilt, the old index refuses to load instead of
silently pointing at the wrong text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np

from rag.chunk import Chunk, chunks_path, load_chunks
from rag.ingest import ROOT

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

INDEX_DIR = ROOT / "data" / "index"
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"

# bge models were trained with this instruction in front of queries (never in front of passages).
QUERY_PREFIX = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
}


@lru_cache(maxsize=2)
def _model(name: str):
    from sentence_transformers import SentenceTransformer  # slow import: only when needed
    from transformers.utils import logging

    logging.disable_progress_bar()
    # device="cpu": the 6 GB GPU is kept for the LLM
    try:  # use the downloaded copy without asking the Hugging Face server for updates
        return SentenceTransformer(name, device="cpu", local_files_only=True)
    except OSError:  # first run on this machine
        return SentenceTransformer(name, device="cpu")


def embed_passages(texts: list[str], model: str = DEFAULT_MODEL) -> np.ndarray:
    return _model(model).encode(texts, normalize_embeddings=True, show_progress_bar=False)


def embed_query(question: str, model: str = DEFAULT_MODEL) -> np.ndarray:
    return embed_passages([QUERY_PREFIX.get(model, "") + question], model)[0]


def index_path(model: str, size: int, overlap: int) -> Path:
    return INDEX_DIR / f"{model.split('/')[-1]}_{size}_{overlap}"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_index(size: int, overlap: int, model: str = DEFAULT_MODEL) -> Path:
    source = chunks_path(size, overlap)
    chunks = load_chunks(source)
    vectors = embed_passages([c.text for c in chunks], model)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    out = index_path(model, size, overlap)
    out.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out / "index.faiss"))
    meta = {"model": model, "size": size, "overlap": overlap, "chunks_sha256": _sha256(source)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


def load_index(
    size: int, overlap: int, model: str = DEFAULT_MODEL
) -> tuple[faiss.Index, list[Chunk]]:
    folder, source = index_path(model, size, overlap), chunks_path(size, overlap)
    rebuild = f"run: uv run python -m rag.embed --size {size} --overlap {overlap} --model {model}"
    if not (folder / "index.faiss").exists():
        raise FileNotFoundError(f"no index in {folder}; {rebuild}")
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    if meta["chunks_sha256"] != _sha256(source):
        raise RuntimeError(f"{source.name} changed after the index was built; {rebuild}")
    return faiss.read_index(str(folder / "index.faiss")), load_chunks(source)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--overlap", type=int, default=32)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()
    start = time.perf_counter()
    out = build_index(args.size, args.overlap, args.model)
    index, _ = load_index(args.size, args.overlap, args.model)
    print(f"{index.ntotal} vectors of {index.d} dimensions -> {out.relative_to(ROOT)} "
          f"in {time.perf_counter() - start:.0f} s")  # fmt: skip


if __name__ == "__main__":
    main()

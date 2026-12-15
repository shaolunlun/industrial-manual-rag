"""Show how the same passage is chunked at each size.

    uv run python scripts/show_chunks.py "Prepare for shutdown" --doc osha3120
"""

from __future__ import annotations

import argparse
import sys

from rag.chunk import STANDARD_SIZES, chunks_path, load_chunks


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # the Windows console defaults to a legacy codepage
    ap = argparse.ArgumentParser()
    ap.add_argument("phrase", help="text to look for (case-insensitive)")
    ap.add_argument("--doc", help="only this document id")
    ap.add_argument("--max", type=int, default=1, help="matches to show per size")
    args = ap.parse_args()

    for size, overlap in STANDARD_SIZES.items():
        hits = [
            c
            for c in load_chunks(chunks_path(size, overlap))
            if args.phrase.lower() in c.text.lower() and args.doc in (None, c.doc_id)
        ]
        print(f"\n{'=' * 90}\nsize {size}, overlap {overlap}: {len(hits)} matching chunk(s)")
        for c in hits[: args.max]:
            where = ", ".join(
                f"PDF p.{p}" + (f" (printed {label})" if label else "")
                for p, label in zip(c.pages, c.labels)
            )
            print(f"--- {c.id} | {c.tokens} tokens | {where} | section: {c.section}\n{c.text}")


if __name__ == "__main__":
    main()

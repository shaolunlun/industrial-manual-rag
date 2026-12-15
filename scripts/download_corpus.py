"""Download the corpus listed in data/sources.yaml into data/raw/ (gitignored).

Usage:
    uv run python scripts/download_corpus.py            # download anything missing
    uv run python scripts/download_corpus.py --force    # re-download everything

For every file it checks that the response really is a PDF (magic bytes "%PDF"), then records
sha256, size and page count in data/sources.lock.json. That lock file IS committed, so a fresh
clone can confirm it is working from byte-identical documents (results are only reproducible
if the inputs are identical).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pymupdf
import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "data" / "sources.yaml"
RAW_DIR = ROOT / "data" / "raw"
LOCK = ROOT / "data" / "sources.lock.json"

# Some government CDNs reject requests that don't look like a browser (we saw HTTP 403 with
# curl's default headers on osha.gov), so send ordinary browser-style headers.
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36",
    "Accept": "application/pdf,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}
MAX_TRIES = 3
PAUSE_S = 1.0  # be polite between requests


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(client: httpx.Client, url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, MAX_TRIES + 1):
        try:
            with client.stream("GET", url) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in r.iter_bytes():
                        f.write(chunk)
            with tmp.open("rb") as f:
                if f.read(4) != b"%PDF":
                    raise ValueError("response is not a PDF (blocked or an HTML error page?)")
            tmp.replace(dest)
            return
        except (httpx.HTTPError, ValueError) as e:
            tmp.unlink(missing_ok=True)
            if attempt == MAX_TRIES:
                raise
            wait = 2**attempt
            print(f"    attempt {attempt} failed ({e}); retrying in {wait}s")
            time.sleep(wait)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download files that already exist")
    args = ap.parse_args()

    sources = yaml.safe_load(SOURCES.read_text(encoding="utf-8"))["sources"]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    old_lock = json.loads(LOCK.read_text(encoding="utf-8")) if LOCK.exists() else {}
    lock: dict[str, dict] = {}
    failures: list[str] = []

    with httpx.Client(headers=HEADERS, follow_redirects=True, timeout=60) as client:
        for s in sources:
            dest = RAW_DIR / s["filename"]
            if dest.exists() and not args.force:
                print(f"[skip] {s['id']}: already downloaded")
            else:
                print(f"[get ] {s['id']}: {s['url']}")
                try:
                    fetch(client, s["url"], dest)
                except Exception as e:  # noqa: BLE001 - report and continue with the rest
                    print(f"[FAIL] {s['id']}: {e}")
                    failures.append(s["id"])
                    continue
                time.sleep(PAUSE_S)

            with pymupdf.open(dest) as doc:
                pages = doc.page_count
            digest = sha256(dest)
            prev = old_lock.get(s["id"], {})
            lock[s["id"]] = {
                "filename": s["filename"],
                "url": s["url"],
                "sha256": digest,
                "bytes": dest.stat().st_size,
                "pages": pages,
                # keep the original date unless the file content changed, so the lock file
                # only shows up in a git diff when a document actually changed
                "downloaded_at": prev["downloaded_at"]
                if prev.get("sha256") == digest and "downloaded_at" in prev
                else datetime.now(timezone.utc).date().isoformat(),
            }
            if prev and prev.get("sha256") != digest:
                print(f"    NOTE: {s['id']} differs from the version in the lock file (publisher updated it?)")

    LOCK.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    total_pages = sum(v["pages"] for v in lock.values())
    total_mb = sum(v["bytes"] for v in lock.values()) / 1e6
    print(f"\n{len(lock)}/{len(sources)} documents, {total_pages} pages, {total_mb:.1f} MB -> {LOCK.relative_to(ROOT)}")
    if failures:
        print(f"FAILED: {', '.join(failures)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

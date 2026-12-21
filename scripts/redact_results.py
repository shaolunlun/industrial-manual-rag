"""Remove AutomationDirect manual text from the saved evaluation logs, so the repo can be public.

The AutomationDirect manuals are copyrighted (free download, not for redistribution). The model's
answers and the judge's records quote them, so before publishing, their text is replaced by a marker:

1. answers.jsonl / judgements.jsonl / judge_check*.json: the text fields (text, withheld, item,
   reason) of every question whose evidence or citations are in an AutomationDirect manual;
2. anywhere in experiments/results: any other string that copies 8 or more words in a row from
   those manuals.

Ids, verdicts, citations, chunk ids, timings and token counts stay, so every number in the
summaries and in table.md can still be recomputed (`rag.evaluate --steps report` uses no text).
The unredacted logs are kept locally in data/cache/results_full/ (gitignored).

    uv run python scripts/redact_results.py            # redact experiments/results in place
    uv run python scripts/redact_results.py --check    # only report; exit 1 if any copy is left

--root and --corpus let it run on another checkout (used once to rewrite the git history).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARK = "[removed: AutomationDirect manual text]"
MANUALS = ("click_", "gs20_")  # doc_id prefixes of the copyrighted documents
TEXT_FIELDS = ("text", "withheld", "item", "reason")
N = 8  # words in a row that count as a copy
WORD = re.compile(r"[a-z0-9]+")


def shingles(text: str) -> set[tuple[str, ...]]:
    words = WORD.findall(text.lower())
    return {tuple(words[i : i + N]) for i in range(len(words) - N + 1)}


def manual_shingles(corpus: Path) -> set[tuple[str, ...]]:
    out: set[tuple[str, ...]] = set()
    for line in corpus.read_text(encoding="utf-8").splitlines():
        page = json.loads(line)
        if page["doc_id"].startswith(MANUALS):
            out |= shingles(" ".join(b["text"] for b in page["blocks"]))
    return out


def scrub(value, manual: set) -> tuple[object, int]:
    """Replace every string that copies the manuals. Returns (new value, strings replaced)."""
    if isinstance(value, str):
        return (MARK, 1) if value != MARK and shingles(value) & manual else (value, 0)
    if isinstance(value, list):
        pairs = [scrub(v, manual) for v in value]
        return [v for v, _ in pairs], sum(n for _, n in pairs)
    if isinstance(value, dict):
        pairs = {k: scrub(v, manual) for k, v in value.items()}
        return {k: v for k, (v, _) in pairs.items()}, sum(n for _, n in pairs.values())
    return value, 0


def redact_record(row: dict, flagged: set[str], manual: set) -> tuple[dict, int]:
    changed = 0
    if row.get("id") in flagged:
        row = dict(row)
        for key in TEXT_FIELDS:
            if isinstance(row.get(key), str) and row[key] and row[key] != MARK:
                row[key], changed = MARK, changed + 1
    row, n = scrub(row, manual)
    return row, changed + n


def manual_questions(root: Path) -> set[str]:
    path = root / "data" / "eval" / "questions.jsonl"
    if not path.exists():
        return set()
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return {q["id"] for q in rows if any(e["doc_id"].startswith(MANUALS) for e in q["evidence"])}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:  # the same format as rag.evaluate writes
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def redact(root: Path, manual: set, write: bool) -> dict[str, int]:
    """Strings replaced per file (only files that change)."""
    results = root / "experiments" / "results"
    if not results.exists():
        return {}
    questions = manual_questions(root)
    report: dict[str, int] = {}
    done: set[Path] = set()

    for answers in sorted(results.glob("*/*/answers.jsonl")):  # a config's split folder
        rows = read_jsonl(answers)
        flagged = questions | {
            r["id"] for r in rows if any(c["doc_id"].startswith(MANUALS) for c in r["citations"])
        }
        for path in (answers, answers.with_name("judgements.jsonl")):
            if not path.exists():
                continue
            pairs = [redact_record(r, flagged, manual) for r in read_jsonl(path)]
            if n := sum(c for _, c in pairs):
                report[path.relative_to(root).as_posix()] = n
                if write:
                    write_jsonl(path, [r for r, _ in pairs])
            done.add(path)

    for path in sorted(results.glob("judge_check*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        pairs = [redact_record(c, questions, manual) for c in data["cases"]]
        data["cases"], n = [c for c, _ in pairs], sum(c for _, c in pairs)
        if n:
            report[path.relative_to(root).as_posix()] = n
            if write:  # the same format as scripts/check_judge.py writes
                path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n",
                                encoding="utf-8", newline="\n")  # fmt: skip
        done.add(path)

    # Everything else (summaries, deviation cases, search setups) holds no answer text; check it.
    for path in sorted(p for p in results.rglob("*.json*") if p not in done):
        if path.suffix == ".jsonl":
            n = sum(scrub(r, manual)[1] for r in read_jsonl(path))
        else:
            n = scrub(json.loads(path.read_text(encoding="utf-8")), manual)[1]
        if n:  # not expected: report it and let a person decide, don't rewrite blindly
            report[f"{path.relative_to(root).as_posix()} (NOT redacted: look at it)"] = n
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only report, change nothing")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--corpus", type=Path, default=ROOT / "data" / "processed" / "pages.jsonl")
    args = ap.parse_args()
    report = redact(args.root, manual_shingles(args.corpus), write=not args.check)
    for path, n in report.items():
        print(f"{n:6} {path}")
    if args.check:
        print("copies of AutomationDirect text left:", sum(report.values()))
        sys.exit(1 if report else 0)


if __name__ == "__main__":
    main()

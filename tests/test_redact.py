"""The redaction that keeps AutomationDirect text out of the published results."""

import json
from pathlib import Path

import pytest

from scripts.redact_results import MARK, manual_shingles, redact

ROOT = Path(__file__).resolve().parents[1]
MANUAL = "Check the torque of the power and control terminal screws and tighten if necessary"
OSHA = "Clear tools and materials from machines and clear employees from the area around them"


def tree(tmp_path: Path) -> Path:
    def jsonl(path: Path, rows: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    jsonl(tmp_path / "corpus.jsonl", [
        {"doc_id": "gs20_ch6", "blocks": [{"text": MANUAL}]},
        {"doc_id": "osha3120", "blocks": [{"text": OSHA}]},
    ])  # fmt: skip
    jsonl(tmp_path / "data/eval/questions.jsonl", [
        {"id": "q1", "evidence": [{"doc_id": "gs20_ch6"}]},
        {"id": "q2", "evidence": [{"doc_id": "osha3120"}]},
        {"id": "q3", "evidence": []},
    ])  # fmt: skip
    run = tmp_path / "experiments/results/cfg/dev"
    answer = {"withheld": "", "citations": [], "hits": [{"chunk_id": "x", "score": 0.7}]}
    jsonl(run / "answers.jsonl", [
        {"id": "q1", "text": "Short paraphrase [1].", **answer},
        {"id": "q2", "text": OSHA + " [1].", **answer},
        # unanswerable, but answered from the manual: flagged through its citation
        {"id": "q3", "text": "Something else.", **answer | {"citations": [{"doc_id": "gs20_ch6"}]}},
    ])  # fmt: skip
    jsonl(run / "judgements.jsonl", [
        {"id": "q1", "check": "cited", "item": "Short paraphrase", "ok": True, "reason": "fine"},
        {"id": "q2", "check": "cited", "item": OSHA, "ok": False, "reason": "says: " + MANUAL},
    ])  # fmt: skip
    return tmp_path


def test_redacts_manual_questions_and_copies_only(tmp_path):
    root = tree(tmp_path)
    manual = manual_shingles(root / "corpus.jsonl")
    report = redact(root, manual, write=True)
    run = root / "experiments/results/cfg/dev"
    answers = {r["id"]: r for r in map(json.loads, (run / "answers.jsonl").open(encoding="utf-8"))}
    verdicts = [json.loads(x) for x in (run / "judgements.jsonl").open(encoding="utf-8")]

    assert answers["q1"]["text"] == MARK  # evidence in the manual, even a paraphrase goes
    assert answers["q1"]["withheld"] == ""  # empty fields stay empty
    assert answers["q2"]["text"] == OSHA + " [1]."  # public-domain OSHA text stays
    assert answers["q3"]["text"] == MARK  # cites the manual
    assert answers["q1"]["hits"] == [{"chunk_id": "x", "score": 0.7}]  # numbers stay
    assert verdicts[0]["item"] == MARK and verdicts[0]["ok"] is True
    assert verdicts[1]["item"] == OSHA and verdicts[1]["reason"] == MARK  # copy caught anywhere
    assert sum(report.values()) == 5

    assert redact(root, manual, write=True) == {}  # running it again changes nothing


@pytest.mark.skipif(not (ROOT / "data/processed/pages.jsonl").exists(),
                    reason="needs the parsed manuals (not in a fresh clone)")  # fmt: skip
def test_committed_results_hold_no_manual_text():
    # If this fails, a new run saved AutomationDirect text: run scripts/redact_results.py.
    manual = manual_shingles(ROOT / "data/processed/pages.jsonl")
    assert redact(ROOT, manual, write=False) == {}

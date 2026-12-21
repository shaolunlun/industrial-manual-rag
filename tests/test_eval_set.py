"""The evaluation-set checker must catch mistakes, not just pass good data."""

import importlib.util

import pytest

from rag.ingest import ROOT

spec = importlib.util.spec_from_file_location("ces", ROOT / "scripts" / "check_eval_set.py")
ces = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ces)

PAGES = {("m", 1): "Wait “ten” minutes – then open.", ("m", 2): "Siemens is mentioned here."}


def question(**changes):
    q = dict(id="q1", type="fact", question="How long?", answer="Ten minutes", key_points=["Ten"],
             evidence=[dict(part=1, doc_id="m", page=1, quote='wait "ten" minutes - then')],
             author="claude", status="draft")  # fmt: skip
    return q | changes


def unanswerable(**changes):
    return question(type="unanswerable", answer=None, key_points=[], evidence=[]) | changes


def test_good_questions_pass():
    qs = [question(), unanswerable(question="Other?", absent=["Fanuc"])]
    assert ces.check_questions(qs, PAGES) == []


@pytest.mark.parametrize(
    "bad",
    [
        question(evidence=[dict(part=1, doc_id="m", page=2, quote="wait ten")]),  # wrong page
        question(evidence=[dict(part=1, doc_id="m", page=9, quote="wait")]),  # no such page
        question(key_points=[]),
        question(type="riddle"),
        unanswerable(absent=["siemens"]),  # it IS in the corpus
        unanswerable(answer="42"),
    ],
)
def test_bad_questions_are_reported(bad):
    assert ces.check_questions([bad], PAGES)


PROC = dict(id="p", doc_id="m", ordered=True,
            steps=[dict(n=1, text="wait", page=1), dict(n=2, text="then open", page=1)])  # fmt: skip


@pytest.mark.parametrize(
    "expected",
    [dict(type="skipped", steps=[3]), dict(type="merged", steps=[1]), dict(type="lost", steps=[1])],
)
def test_bad_deviations_are_reported(expected):
    case = dict(id="d1", procedure="p", split="dev", expected=[expected])
    assert ces.check_deviations([case], [PROC], PAGES)
    good = dict(id="d1", procedure="p", split="dev", expected=[dict(type="merged", steps=[1, 2])])
    assert ces.check_deviations([good], [PROC], PAGES) == []


def test_case_without_a_documented_procedure():
    none = dict(id="d1", procedure=None, split="dev", expected=[])
    assert ces.check_deviations([none], [PROC], PAGES) == []
    flagged = none | dict(expected=[dict(type="skipped", steps=[1])])
    assert ces.check_deviations([flagged], [PROC], PAGES)
    assert ces.check_deviations([none | dict(split="train")], [PROC], PAGES)

"""The deviation agent without a real LLM: classification rules and the graph's routing.

The alignments here are made up; none comes from an evaluation case.
"""

import json

import pytest

from rag import agent
from rag.agent import classify, longest_increasing
from rag.llm import Completion


def skipped(*s):
    return [{"type": "skipped", "steps": [x]} for x in s]


@pytest.mark.parametrize(
    "alignment, n, ordered, expected",
    [
        ([[1], [2], [3], [4]], 4, True, []),
        ([[1], [], [2], [3]], 3, True, []),  # an extra action is not a deviation
        ([[1], [2], [2], [3]], 3, True, []),  # one step done in two actions is not either
        ([[1], [3], [4]], 4, True, skipped(2)),
        ([[1, 2], [3]], 3, True, [{"type": "merged", "steps": [1, 2]}]),
        ([[1], [3], [2], [4]], 4, True, [{"type": "reordered", "steps": [2]}]),  # 2 or 3 moved
        ([[4], [1], [2], [3]], 4, True, [{"type": "reordered", "steps": [4]}]),
        ([[1], [5], [2], [3], [4]], 5, True, [{"type": "reordered", "steps": [5]}]),
        ([[3], [1], [2]], 3, False, []),  # no required order: nothing can be reordered
        ([[1, 3], [4]], 4, True, [{"type": "merged", "steps": [1, 3]}, *skipped(2)]),
        # a tie (step 1 or step 2 moved): the step done later is the one flagged, as in 1,3,2,4
        ([[2], [1, 3]], 3, True,
         [{"type": "merged", "steps": [1, 3]}, {"type": "reordered", "steps": [1]}]),
        ([[], []], 2, True, skipped(1, 2)),
    ],
)  # fmt: skip
def test_classify(alignment, n, ordered, expected):
    assert classify(alignment, n, ordered) == expected


def test_longest_increasing():
    assert longest_increasing([1, 2, 6, 3, 4, 5]) == [1, 2, 3, 4, 5]
    assert longest_increasing([]) == []
    assert len(longest_increasing([3, 4, 1, 2])) == 2


def test_clean_alignment_ignores_what_does_not_exist():
    actions = [
        {"action": 1, "steps": [1, 9]},
        {"action": 7, "steps": [2]},
        {"action": 2, "steps": []},
    ]
    assert agent.clean_alignment(actions, 3, 4) == [[1], [], []]


PROC = {"id": "p", "title": "Change a fuse", "doc_id": "d", "pages": [1], "ordered": True,
        "steps": [{"n": i, "text": t, "page": 1} for i, t in
                  enumerate(["Switch off", "Open the cover", "Replace the fuse"], 1)]}  # fmt: skip


class FakeLLM:
    """Answers each kind of question from a script, and records what it was asked."""

    def __init__(self, replies: dict[str, object]):
        self.replies, self.asked = replies, []

    def chat(self, system, user, max_tokens=800, schema=None):
        kind = next(k for k, prompt in [("choose", agent.CHOOSE), ("align", agent.ALIGN),
                                        ("locate", agent.LOCATE), ("confirm", agent.CONFIRM)]
                    if system == prompt)  # fmt: skip
        self.asked.append(kind)
        reply = self.replies[kind]
        reply = reply.pop(0) if isinstance(reply, list) else reply
        return Completion(json.dumps(reply), 100, 10, 0.1, "stop")


def actions(*steps):
    return {"actions": [{"action": i, "why": "", "steps": s} for i, s in enumerate(steps, 1)]}


def test_recheck_runs_once_and_can_remove_a_false_flag():
    # first alignment misses step 2; the re-check finds it in action 2
    llm = FakeLLM({"align": actions([1], [], [3]), "locate": {"why": "", "actions": [2]}})
    report = agent.check_procedure(
        ["off", "cover off", "new fuse"], procedure=PROC, llm=llm, use_recheck=True
    )
    assert report["first_flags"] == skipped(2)
    assert report["deviations"] == []
    assert llm.asked == ["align", "locate"]


def test_confirm_can_split_a_false_merge():
    llm = FakeLLM({
        "align": actions([1, 2], [3]),
        "confirm": {"steps": [{"step": 1, "why": "", "performed": True},
                              {"step": 2, "why": "", "performed": False}]},
        "locate": {"why": "", "actions": []},
    })  # fmt: skip
    report = agent.check_procedure(["off", "new fuse"], procedure=PROC, llm=llm, use_recheck=True)
    assert [d["type"] for d in report["deviations"]] == ["skipped"]
    assert report["deviations"][0]["steps"] == [2]
    assert llm.asked == ["align", "confirm"]  # one round of re-checking, not a second


def test_no_recheck_when_nothing_is_flagged_or_when_turned_off():
    llm = FakeLLM({"align": actions([1], [2], [3])})
    report = agent.check_procedure(["a", "b", "c"], procedure=PROC, llm=llm, use_recheck=True)
    assert report["llm_calls"] == 1
    llm = FakeLLM({"align": actions([1], [], [3])})
    report = agent.check_procedure(["a", "b", "c"], procedure=PROC, llm=llm)  # off by default
    assert report["llm_calls"] == 1 and report["deviations"][0]["pages"] == [1]


def test_no_matching_procedure_stops_before_comparing(monkeypatch):
    import numpy as np

    monkeypatch.setattr(agent, "procedure_library", lambda: (np.ones((1, 3)), [PROC]))
    monkeypatch.setattr(agent, "embed_query", lambda q: np.ones(3))
    llm = FakeLLM({"choose": {"why": "", "procedure": "none"}})
    report = agent.check_procedure(["changed the oil"], llm=llm)
    assert report["procedure"] is None and report["deviations"] == []
    assert llm.asked == ["choose"]

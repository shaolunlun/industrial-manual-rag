"""The API without models: the services are replaced by fakes, so no Ollama and no index needed.

TestClient(app) without `with` doesn't run the startup code, which would load the real models.
"""

import json

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import APIConnectionError

import api.main as api
from rag.chunk import Chunk
from rag.llm import Completion, LLMConfig
from rag.retrieve import Hit

PROC = {"id": "fuse", "title": "Change a fuse", "doc_id": "d", "pages": [3], "ordered": True,
        "steps": [{"n": i, "text": t, "page": 3} for i, t in
                  enumerate(["Switch off", "Open the cover", "Replace the fuse"], 1)]}  # fmt: skip
CHUNK = Chunk("d:256:0001", "d", "Fuse manual", "Fuses", "Switch off before opening.", 6, [3], ["3-1"],
              [[3, 0, 26]])  # fmt: skip


class FakeRetriever:
    def __init__(self, score=0.8):
        self.chunks, self.score = [CHUNK], score

    def search(self, question, k=5):
        return [Hit(CHUNK, self.score)]


class FakeLLM:
    def __init__(self, replies=None, error=None):
        self.config = LLMConfig("http://localhost:1/v1", "fake-model", "x", "none")
        self.replies, self.error = list(replies or []), error

    def chat(self, system, user, max_tokens=800, schema=None):
        if self.error:
            raise self.error
        return Completion(self.replies.pop(0), 50, 10, 0.2, "stop")


def client(retriever=None, llm=None) -> TestClient:
    api.app.state.services = api.Services(retriever or FakeRetriever(), llm or FakeLLM(),
                                          {"fuse": PROC})  # fmt: skip
    return TestClient(api.app)


def test_ask_returns_the_answer_with_its_citations():
    r = client(llm=FakeLLM(["Switch off first [1]."])).post(
        "/ask", json={"question": "First step?"}
    )
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "Switch off first [1]." and not body["refused"]
    assert body["citations"][0] | {"text": ""} == {
        "number": 1,
        "doc_id": "d",
        "title": "Fuse manual",
        "page": 3,
        "label": "3-1",
        "text": "",
    }
    assert body["retrieved"] == [
        {"chunk_id": "d:256:0001", "doc_id": "d", "pages": [3], "score": 0.8}
    ]


def test_ask_refuses_without_calling_the_llm_when_nothing_is_close():
    r = client(retriever=FakeRetriever(score=0.1), llm=FakeLLM(error=AssertionError("called")))
    body = r.post("/ask", json={"question": "Siemens S7 wiring?"}).json()
    assert body["refused"] and body["refusal_reason"] == "low_score" and body["citations"] == []


@pytest.mark.parametrize("question", ["", "hi", "x" * 1001])
def test_ask_rejects_bad_questions(question):
    assert client().post("/ask", json={"question": question}).status_code == 422


def test_llm_down_is_503():
    error = APIConnectionError(request=httpx.Request("POST", "http://localhost:1/v1"))
    r = client(llm=FakeLLM(error=error)).post("/ask", json={"question": "First step?"})
    assert r.status_code == 503 and "Ollama" in r.json()["detail"]


def test_procedures_lists_the_library():
    body = client().get("/procedures").json()
    assert [p["id"] for p in body] == ["fuse"] and len(body[0]["steps"]) == 3


def alignment(*steps):
    return json.dumps({"actions": [{"action": i, "why": "", "steps": s}
                                   for i, s in enumerate(steps, 1)]})  # fmt: skip


def test_check_with_a_chosen_procedure():
    llm = FakeLLM([alignment([1], [3])])
    r = client(llm=llm).post("/check_procedure", json={
        "actions": ["Turned it off", "  ", "Put in a new fuse"], "procedure_id": "fuse"})  # fmt: skip
    body = r.json()
    assert r.status_code == 200 and body["chosen_by"] == "user"
    assert body["procedure"]["id"] == "fuse"
    assert [(d["type"], d["steps"], d["pages"]) for d in body["deviations"]] == [
        ("skipped", [2], [3])
    ]
    assert body["alignment"] == [[1], [3]]  # the blank action was dropped


def test_check_unknown_procedure_is_404():
    r = client().post("/check_procedure", json={"actions": ["a"], "procedure_id": "nope"})
    assert r.status_code == 404


@pytest.mark.parametrize("actions", [[], ["  "], ["a"] * 31])
def test_check_rejects_bad_actions(actions):
    assert client().post("/check_procedure", json={"actions": actions}).status_code == 422


def test_check_reports_when_no_procedure_matches(monkeypatch):
    def nothing(*args, **kwargs):
        return {
            "procedure": None,
            "deviations": [],
            "alignment": [],
            "llm_calls": 1,
            "seconds": 0.1,
            "message": "No documented procedure in the library matches.",
        }

    monkeypatch.setattr(api, "check_procedure", nothing)
    body = client().post("/check_procedure", json={"actions": ["Changed the oil"]}).json()
    assert body["procedure"] is None and body["chosen_by"] == "agent" and body["message"]


def test_health_says_when_the_llm_is_unreachable():
    body = client().get("/health").json()
    assert body["status"] == "ok" and body["llm_reachable"] is False and body["chunks"] == 1

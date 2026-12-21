"""The safeguards for hosted models, with a fake client: no request leaves the laptop."""

from types import SimpleNamespace as NS

import pytest

from rag import llm as module
from rag.llm import LLM, DailyLimitReached, LLMConfig, count_request, duration

HEADERS = {"x-ratelimit-remaining-tokens": "8000", "x-ratelimit-reset-tokens": "1s"}


@pytest.fixture
def hosted(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "HOSTED_CACHE", tmp_path / "cache")
    monkeypatch.setattr(module, "REQUEST_COUNT", tmp_path / "count.json")
    monkeypatch.setenv("GROQ_DAILY_REQUEST_LIMIT", "2")
    llm = LLM(LLMConfig("https://example.test/v1", "m", "key", "low"))
    sent = []

    def create(**request):
        sent.append(request)
        reply = NS(
            usage=NS(prompt_tokens=10, completion_tokens=3),
            choices=[NS(message=NS(content=" Yes [1]. "), finish_reason="stop")],
        )
        return NS(parse=lambda: reply, headers=HEADERS)

    llm._client = NS(chat=NS(completions=NS(with_raw_response=NS(create=create))))
    return llm, sent


def test_the_same_hosted_request_is_only_sent_once(hosted):
    llm, sent = hosted
    first, second = llm.chat("s", "u"), llm.chat("s", "u")
    assert first == second and first.text == "Yes [1]." and len(sent) == 1


def test_hosted_requests_stop_at_the_daily_limit(hosted):
    llm, sent = hosted
    llm.chat("s", "one"), llm.chat("s", "two")
    with pytest.raises(DailyLimitReached):
        llm.chat("s", "three")
    assert len(sent) == 2
    assert llm.chat("s", "one").text == "Yes [1]."  # saved replies still work


def test_only_localhost_counts_as_local():
    assert not LLMConfig("http://localhost:11434/v1", "m", "k", "").hosted
    assert not LLMConfig("http://host.docker.internal:11434/v1", "m", "k", "").hosted  # Docker
    assert LLMConfig("https://localhost.example.com/v1", "m", "k", "").hosted


def test_groq_key_is_never_sent_to_the_default_local_address(monkeypatch):
    monkeypatch.delenv("GROQ_BASE_URL", raising=False)
    assert LLMConfig.from_env("GROQ").base_url.startswith("https://api.groq.com/")


def test_duration():
    assert duration("1m2.5s") == 62.5 and duration("340ms") == pytest.approx(0.34)

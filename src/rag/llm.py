"""One LLM client for every provider that speaks the OpenAI API (Ollama, Groq, ...).

Provider, model and key come from .env (see .env.example), so switching is a config change.
With nothing set, it uses the local Ollama model, which costs nothing.

Hosted calls (anything that isn't localhost) get three safeguards, because the free tier allows few
requests a day: every reply is saved and never asked for twice; every request is counted, and the
client stops before the daily limit; and it waits when the tokens for this minute are used up.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime

from dotenv import load_dotenv
from openai import APIConnectionError, InternalServerError, OpenAI, RateLimitError

from rag.chunk import count_tokens
from rag.ingest import ROOT


# Used when .env doesn't say otherwise. The judge is from another model family than the generator,
# because a model tends to rate its own kind of answer too highly.
DEFAULT_MODELS = {
    "LLM": "qwen3-8b-rag", "JUDGE": "granite4.1-8b-judge", "GROQ": "openai/gpt-oss-20b",
}  # fmt: skip
LOCAL_URL = "http://localhost:11434/v1"
DEFAULT_URLS = {"GROQ": "https://api.groq.com/openai/v1"}
# gpt-oss always reasons before it answers; "low" is the least it can do.
DEFAULT_EFFORT = {"GROQ": "low"}

HOSTED_CACHE = ROOT / "data" / "cache" / "hosted"
REQUEST_COUNT = ROOT / "data" / "cache" / "hosted_requests.json"
DAILY_REQUEST_LIMIT = 90  # for all hosted models together


class DailyLimitReached(RuntimeError):
    """No more hosted requests today. Saved replies stay usable, so a run can continue tomorrow."""


class PromptTruncated(RuntimeError):
    """The provider read far fewer tokens than we sent."""


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    model: str
    api_key: str = field(repr=False)  # never shows up in a printed or logged config
    reasoning_effort: str  # "none" turns qwen3's thinking mode off; "" = don't send the setting

    @classmethod
    def from_env(cls, prefix: str = "LLM", model: str | None = None) -> LLMConfig:
        load_dotenv(ROOT / ".env")
        return cls(
            base_url=os.getenv(f"{prefix}_BASE_URL", DEFAULT_URLS.get(prefix, LOCAL_URL)),
            model=model or os.getenv(f"{prefix}_MODEL", DEFAULT_MODELS.get(prefix, "")),
            api_key=os.getenv(f"{prefix}_API_KEY", "ollama"),
            reasoning_effort=os.getenv(
                f"{prefix}_REASONING_EFFORT", DEFAULT_EFFORT.get(prefix, "none")
            ),
        )

    @property
    def hosted(self) -> bool:
        """host.docker.internal is this laptop seen from inside a Docker container (Phase 7):
        without it, the containerised API counted every Ollama call against Groq's daily limit."""
        return not re.match(
            r"https?://(localhost|127\.0\.0\.1|host\.docker\.internal)[:/]", self.base_url
        )


@dataclass
class Completion:
    text: str
    prompt_tokens: int
    output_tokens: int
    seconds: float
    finish_reason: str  # "stop", or "length" if it was cut off at max_tokens


class LLM:
    def __init__(self, config: LLMConfig | None = None):
        self.config = config or LLMConfig.from_env()
        # max_retries=0 for hosted models: the library's own retries would not be counted
        self._client = OpenAI(
            base_url=self.config.base_url, api_key=self.config.api_key, timeout=300,
            max_retries=0 if self.config.hosted else 2,
        )  # fmt: skip
        self._tokens_left, self._refilled_at = float("inf"), 0.0
        self.limits: dict[str, str] = {}  # rate-limit headers of the last hosted reply

    def chat(
        self, system: str, user: str, max_tokens: int = 800, schema: dict | None = None
    ) -> Completion:
        """With a JSON schema, the model can only produce text that fits it."""
        extra = {}
        if schema:
            extra["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "result", "strict": True, "schema": schema},
            }
        if self.config.reasoning_effort:
            extra["reasoning_effort"] = self.config.reasoning_effort
        if self.config.reasoning_effort not in ("", "none"):
            max_tokens += 1200  # the hidden reasoning counts as output too
        request = dict(
            model=self.config.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0,  # repeatable within a session, but answers can still differ between sessions
            max_tokens=max_tokens,
            **extra,
        )
        if self.config.hosted:
            return self._hosted(request, system + user)
        start = time.perf_counter()
        return self._completion(
            self._client.chat.completions.create(**request), start, system + user
        )

    def _completion(self, r, start: float, prompt: str) -> Completion:
        seconds = time.perf_counter() - start
        check_not_truncated(prompt, r.usage.prompt_tokens)
        choice = r.choices[0]
        return Completion(
            (choice.message.content or "").strip(),
            r.usage.prompt_tokens, r.usage.completion_tokens, seconds, choice.finish_reason,
        )  # fmt: skip

    def _hosted(self, request: dict, prompt: str) -> Completion:
        """`seconds` is the successful request only, without waiting for the rate limit."""
        key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        path = HOSTED_CACHE / f"{key}.json"
        if path.exists():
            return Completion(**json.loads(path.read_text(encoding="utf-8")))

        for attempt in range(6):
            need = 1.3 * count_tokens(prompt) + request["max_tokens"]  # 1.3: another tokenizer
            if need > self._tokens_left:
                time.sleep(max(0.0, self._refilled_at - time.monotonic()))
            count_request()
            start = time.perf_counter()
            try:
                raw = self._client.chat.completions.with_raw_response.create(**request)
            except (RateLimitError, APIConnectionError, InternalServerError) as error:
                response = getattr(error, "response", None)
                asked = response.headers.get("retry-after") if response is not None else None
                wait = float(asked) if asked else 5 * 2**attempt
                if attempt == 5 or wait > 180:  # a wait this long means the daily limit
                    raise
                print(f"  {type(error).__name__}: waiting {wait:.0f} s", flush=True)
                time.sleep(wait)
                continue
            result = self._completion(raw.parse(), start, prompt)
            self._read_limits(raw.headers)
            HOSTED_CACHE.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(asdict(result), ensure_ascii=False), encoding="utf-8")
            return result
        raise AssertionError("unreachable")

    def _read_limits(self, headers) -> None:
        self.limits = {k: v for k, v in headers.items() if k.startswith("x-ratelimit")}
        if left := headers.get("x-ratelimit-remaining-tokens"):
            self._tokens_left = int(left)
            wait = duration(headers.get("x-ratelimit-reset-tokens", "60s"))
            self._refilled_at = time.monotonic() + wait + 1


def duration(text: str) -> float:
    """'1m2.5s' or '340ms' -> seconds"""
    unit = {"h": 3600, "m": 60, "s": 1, "ms": 0.001}
    return sum(float(n) * unit[u] for n, u in re.findall(r"([\d.]+)(ms|h|m|s)", text))


def count_request() -> int:
    """Count one hosted request, failed ones included, and refuse the one over the daily limit."""
    limit = int(os.getenv("GROQ_DAILY_REQUEST_LIMIT", DAILY_REQUEST_LIMIT))
    today = datetime.now(UTC).date().isoformat()
    counts = json.loads(REQUEST_COUNT.read_text()) if REQUEST_COUNT.exists() else {}
    if counts.get(today, 0) >= limit:
        raise DailyLimitReached(f"{limit} hosted requests made today (UTC); continue tomorrow")
    counts[today] = counts.get(today, 0) + 1
    REQUEST_COUNT.parent.mkdir(parents=True, exist_ok=True)
    REQUEST_COUNT.write_text(json.dumps(counts))
    return counts[today]


def check_not_truncated(prompt: str, tokens_read: int) -> None:
    """Ollama cuts prompts longer than its context window without any error, so compare counts.

    Our count uses the embedding model's tokenizer, so it is only an estimate. Ollama cuts a
    too-long prompt to about half the window, which is a big enough drop to see anyway.
    """
    expected = count_tokens(prompt)
    if tokens_read < 0.7 * expected:
        raise PromptTruncated(
            f"sent about {expected} tokens but the model read {tokens_read}. "
            "Its context window is too small: see ollama/qwen3-8b-rag.Modelfile"
        )

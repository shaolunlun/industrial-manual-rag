"""One LLM client for every provider that speaks the OpenAI API (Ollama, Groq, ...).

Provider, model and key come from .env (see .env.example), so switching is a config change.
With nothing set, it uses the local Ollama model, which costs nothing.

NOT READY FOR GROQ YET: the response cache and daily request counter come with the hosted
comparison in Phase 5. Until then, keep LLM_BASE_URL local.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

from dotenv import load_dotenv
from openai import OpenAI

from rag.chunk import count_tokens
from rag.ingest import ROOT


# Used when .env doesn't say otherwise. The judge is from another model family than the generator,
# because a model tends to rate its own kind of answer too highly.
DEFAULT_MODELS = {"LLM": "qwen3-8b-rag", "JUDGE": "granite4.1-8b-judge"}


class PromptTruncated(RuntimeError):
    """The provider read far fewer tokens than we sent."""


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    model: str
    api_key: str = field(repr=False)  # never shows up in a printed or logged config
    reasoning_effort: str  # "none" turns qwen3's thinking mode off; "" = don't send the setting

    @classmethod
    def from_env(cls, prefix: str = "LLM") -> LLMConfig:
        load_dotenv(ROOT / ".env")
        return cls(
            base_url=os.getenv(f"{prefix}_BASE_URL", "http://localhost:11434/v1"),
            model=os.getenv(f"{prefix}_MODEL", DEFAULT_MODELS.get(prefix, "")),
            api_key=os.getenv(f"{prefix}_API_KEY", "ollama"),
            reasoning_effort=os.getenv(f"{prefix}_REASONING_EFFORT", "none"),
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
        self._client = OpenAI(
            base_url=self.config.base_url, api_key=self.config.api_key, timeout=300
        )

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
        start = time.perf_counter()
        r = self._client.chat.completions.create(
            model=self.config.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0,  # repeatable within a session, but answers can still differ between sessions
            max_tokens=max_tokens,
            **extra,
        )
        seconds = time.perf_counter() - start
        check_not_truncated(system + user, r.usage.prompt_tokens)
        choice = r.choices[0]
        return Completion(
            (choice.message.content or "").strip(),
            r.usage.prompt_tokens, r.usage.completion_tokens, seconds, choice.finish_reason,
        )  # fmt: skip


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

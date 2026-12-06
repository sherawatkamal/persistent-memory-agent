"""Model providers behind one small interface."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from typing import Any, Protocol

import anthropic
import httpx
from pydantic import BaseModel

from learnmem.config import Settings


class LLMError(RuntimeError):
    """The provider could not produce a response."""


class LLMResponse(BaseModel):
    text: str
    input_tokens: int = 0
    output_tokens: int = 0


class LLM(Protocol):
    model: str

    def complete(self, system: str, user: str, schema: dict[str, Any] | None) -> LLMResponse: ...


class OpenAICompatibleLLM:
    """Servers exposing ``/chat/completions``: MLX, Ollama, vLLM and hosted APIs."""

    def __init__(
        self,
        settings: Settings,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not settings.llm_model:
            raise ValueError("MEM_LLM_MODEL is required for this provider")
        self.model, self.settings, self.sleep = settings.llm_model, settings, sleep
        key = settings.llm_api_key.get_secret_value()
        self.client = httpx.Client(
            base_url=settings.llm_base_url.rstrip("/") + "/",
            timeout=settings.request_timeout_s,
            headers={"Authorization": f"Bearer {key}"} if key else {},
            transport=transport,
        )

    def complete(self, system: str, user: str, schema: dict[str, Any] | None) -> LLMResponse:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": self.settings.max_tokens,
            "temperature": 0,
        }
        for attempt in range(self.settings.max_retries + 1):
            last = attempt == self.settings.max_retries
            try:
                response = self.client.post("chat/completions", json=body)
            except httpx.TransportError as exc:
                if last:
                    raise LLMError(f"cannot reach model server: {type(exc).__name__}") from exc
            else:
                if response.is_success:
                    try:
                        data = response.json()
                        return LLMResponse(
                            text=data["choices"][0]["message"]["content"] or "",
                            input_tokens=data["usage"]["prompt_tokens"],
                            output_tokens=data["usage"]["completion_tokens"],
                        )
                    except (ValueError, KeyError, IndexError, TypeError) as exc:
                        raise LLMError("provider returned an unexpected response") from exc
                if last or not (response.status_code == 429 or response.status_code >= 500):
                    raise LLMError(f"provider returned HTTP {response.status_code}")
            self.sleep(min(2.0**attempt, 10))
        raise AssertionError("unreachable")


class AnthropicLLM:
    """Official SDK. Sampling parameters are omitted: current models reject them."""

    def __init__(self, settings: Settings, client: Any = None) -> None:
        if not settings.llm_model:
            raise ValueError("MEM_LLM_MODEL is required for this provider")
        self.model, self.max_tokens = settings.llm_model, settings.max_tokens
        self.client = client or anthropic.Anthropic(
            api_key=settings.llm_api_key.get_secret_value() or None,
            timeout=settings.request_timeout_s,
            max_retries=settings.max_retries,
        )

    def complete(self, system: str, user: str, schema: dict[str, Any] | None) -> LLMResponse:
        extra: dict[str, Any] = {}
        if schema:
            extra["output_config"] = {"format": {"type": "json_schema", "schema": schema}}
        try:
            message = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                **extra,
            )
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Anthropic API returned HTTP {exc.status_code}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("cannot reach the Anthropic API") from exc
        if message.stop_reason == "refusal":
            raise LLMError("the model declined the request")
        return LLMResponse(
            text="".join(b.text for b in message.content if b.type == "text"),
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
        )


class MockLLM:
    """Deterministic stand-in for tests and keyless demos. It is not a model.

    Extraction follows a few fixed sentence patterns; replies list the memories they were given.
    """

    model = "mock-rules"
    RULES = (
        (r"\bI(?:'d| would)? (?:really )?prefer (.+?)(?:[.!]|$)", "preference", "study_format"),
        (r"\bmy goal is (?:to )?(.+?)(?:[.!]|$)", "goal", "main_goal"),
        (r"\bI(?:'m| am) (?:a |an )?(beginner|intermediate|advanced)\b", "level", "skill_level"),
        (r"\bI (?:can )?study (.+?)(?:[.!]|$)", "schedule", "study_time"),
    )

    def complete(self, system: str, user: str, schema: dict[str, Any] | None) -> LLMResponse:
        if schema is None:
            used = re.findall(r"^- (.+)$", user.split("</memories>")[0], re.MULTILINE)
            return LLMResponse(text="Mock reply. Memories used: " + ("; ".join(used) or "none"))
        message = user.rsplit("<message>", 1)[-1].split("</message>")[0]
        operations: list[dict[str, Any]] = []
        forget = re.search(r"\bforget (?:that |about )?(?:my |I )?(.+?)(?:[.!]|$)", message, re.I)
        if forget:
            for key, text in re.findall(r'key="([^"]+)">([^<]*)<', user):
                if any(w in text.lower() for w in forget.group(1).lower().split() if len(w) > 3):
                    operations.append({"op": "forget", "key": key, "evidence": forget.group(0)})
        for pattern, category, key in self.RULES:
            for match in re.finditer(pattern, message, re.IGNORECASE):
                operations.append(
                    {
                        "op": "remember",
                        "category": category,
                        "key": key,
                        "text": match.group(0).strip(" .!"),
                        "evidence": match.group(0).strip(" .!"),
                    }
                )
        return LLMResponse(text=json.dumps({"operations": operations}))


def build_llm(settings: Settings) -> LLM:
    if settings.llm_provider == "openai-compatible":
        return OpenAICompatibleLLM(settings)
    if settings.llm_provider == "anthropic":
        return AnthropicLLM(settings)
    return MockLLM()

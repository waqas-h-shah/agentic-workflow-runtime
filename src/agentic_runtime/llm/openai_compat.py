"""OpenAI-compatible chat completions client.

Any endpoint that speaks ``POST /chat/completions`` works, including the
OpenAI API and local compatible servers. The client is used only when an API
key is configured; tests inject ``httpx.MockTransport`` and never hit the network.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

import httpx

from agentic_runtime.errors import LLMError
from agentic_runtime.llm.base import LLMMessage, LLMResponse
from agentic_runtime.version import __version__

_TRANSIENT_STATUS = {408, 409, 429, 500, 502, 503, 504}
Sleeper = Callable[[float], Awaitable[None]]


class OpenAICompatibleLLM:
    """Chat-completions client with exponential backoff on transient HTTP failures."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        timeout_s: float = 60.0,
        max_output_tokens: int = 2000,
        max_retries: int = 2,
        retry_base_delay_s: float = 0.2,
        retry_max_delay_s: float = 8.0,
        client: httpx.AsyncClient | None = None,
        sleeper: Sleeper | None = None,
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.max_output_tokens = max_output_tokens
        self.max_retries = max_retries
        self.retry_base_delay_s = retry_base_delay_s
        self.retry_max_delay_s = retry_max_delay_s
        self._client = client
        self._sleeper = sleeper

    async def complete(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.0,
    ) -> LLMResponse:
        delay = self.retry_base_delay_s
        last_error: LLMError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return await self._once(messages, temperature=temperature)
            except LLMError as exc:
                last_error = exc
                if not exc.transient or attempt >= self.max_retries:
                    raise
                sleeper = self._sleeper or _default_sleep
                await sleeper(delay)
                delay = min(delay * 2, self.retry_max_delay_s)
        assert last_error is not None
        raise last_error

    async def _once(self, messages: list[LLMMessage], *, temperature: float) -> LLMResponse:
        payload = {
            "model": self.model,
            "temperature": temperature,
            "max_tokens": self.max_output_tokens,
            "response_format": {"type": "json_object"},
            "messages": [{"role": message.role, "content": message.content} for message in messages],
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": f"agentic-workflow-runtime/{__version__}",
        }
        owns_client = self._client is None
        client = self._client or httpx.AsyncClient(timeout=self.timeout_s)
        try:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
            )
        except httpx.HTTPError as exc:
            raise LLMError(f"LLM request failed: {exc}", transient=True) from exc
        finally:
            if owns_client:
                await client.aclose()
        if response.status_code >= 400:
            body = response.text[:500]
            raise LLMError(
                f"LLM request failed with HTTP {response.status_code}: {body}",
                transient=response.status_code in _TRANSIENT_STATUS,
                status_code=response.status_code,
            )
        try:
            data = response.json()
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise LLMError("LLM response did not contain a message", transient=False) from exc
        if not isinstance(content, str) or not content.strip():
            raise LLMError("LLM response message was empty", transient=False)
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or max(1, len(str(payload)) // 4))
        completion_tokens = int(usage.get("completion_tokens") or max(1, len(content) // 4))
        return LLMResponse(
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )


async def _default_sleep(delay: float) -> None:
    import asyncio

    await asyncio.sleep(delay)

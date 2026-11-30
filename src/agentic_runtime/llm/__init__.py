"""Pluggable LLM backends."""

from agentic_runtime.config import Settings
from agentic_runtime.llm.base import LLMMessage, LLMProvider, LLMResponse
from agentic_runtime.llm.mock import DeterministicMockLLM, ScriptedLLMProvider
from agentic_runtime.llm.openai_compat import OpenAICompatibleLLM

__all__ = [
    "DeterministicMockLLM",
    "LLMMessage",
    "LLMProvider",
    "LLMResponse",
    "OpenAICompatibleLLM",
    "ScriptedLLMProvider",
    "build_llm_provider",
]


def build_llm_provider(settings: Settings) -> LLMProvider:
    """Use an OpenAI-compatible client when ``OPENAI_API_KEY`` is set, otherwise the mock."""

    if settings.openai_api_key:
        return OpenAICompatibleLLM(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            model=settings.openai_model,
            timeout_s=settings.openai_timeout_s,
            max_retries=settings.llm_max_retries,
            retry_base_delay_s=settings.retry_base_delay_s,
            retry_max_delay_s=min(settings.retry_max_delay_s, 8.0),
        )
    return DeterministicMockLLM()

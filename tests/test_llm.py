"""Offline mock routing and the OpenAI-compatible client."""

import json

import httpx
import pytest

from agentic_runtime.config import Settings
from agentic_runtime.errors import LLMError
from agentic_runtime.llm import build_llm_provider
from agentic_runtime.llm.base import LLMMessage
from agentic_runtime.llm.mock import DeterministicMockLLM, ScriptedLLMProvider
from agentic_runtime.llm.openai_compat import OpenAICompatibleLLM
from agentic_runtime.llm.parsing import extract_json


def test_extract_json_accepts_fences_and_a_preamble() -> None:
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('sure {"b": 2} thanks') == {"b": 2}
    with pytest.raises(ValueError):
        extract_json("no object here")


@pytest.mark.asyncio
async def test_mock_routes_incident_and_critic_prompts() -> None:
    llm = DeterministicMockLLM()
    plan = await llm.complete(
        [
            LLMMessage(role="system", content="planner"),
            LLMMessage(
                role="user",
                content="TASK: plan\nMODE: create\nGOAL:\nTriage the checkout incident\n\nFEEDBACK:\n(none)\n",
            ),
        ]
    )
    payload = json.loads(plan.content)
    assert any(step["tool"] == "http_fetch" for step in payload["steps"])
    critic = await llm.complete(
        [
            LLMMessage(role="system", content="critic"),
            LLMMessage(
                role="user",
                content=(
                    'TASK: critic\nSTEP:\n{"acceptance_criteria":["contains:result"]}\n\nOUTPUT_JSON:\n{"result": 4}\n'
                ),
            ),
        ]
    )
    assert json.loads(critic.content)["decision"] == "approve"
    rejected = await llm.complete(
        [
            LLMMessage(role="user", content='TASK: critic\nSTEP:\n{}\n\nOUTPUT_JSON:\n{"force_replan": true}\n'),
        ]
    )
    assert json.loads(rejected.content)["decision"] == "replan"


def test_provider_selection_follows_the_api_key() -> None:
    mock = build_llm_provider(Settings(openai_api_key=None, database_path=":memory:"))
    live = build_llm_provider(Settings(openai_api_key="test-key", database_path=":memory:"))
    assert isinstance(mock, DeterministicMockLLM)
    assert isinstance(live, OpenAICompatibleLLM)


@pytest.mark.asyncio
async def test_openai_compatible_client_parses_usage_and_retries() -> None:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        body = json.loads(request.content.decode())
        assert body["model"] == "gpt-test"
        assert body["response_format"] == {"type": "json_object"}
        assert request.headers["authorization"] == "Bearer test-key"
        assert request.url.path == "/v1/chat/completions"
        if calls["count"] == 1:
            return httpx.Response(503, json={"error": "unavailable"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 4},
            },
        )

    delays: list[float] = []

    async def sleeper(delay: float) -> None:
        delays.append(delay)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="https://llm.example/v1")
    llm = OpenAICompatibleLLM(
        api_key="test-key",
        base_url="https://llm.example/v1",
        model="gpt-test",
        max_retries=1,
        retry_base_delay_s=0.25,
        client=client,
        sleeper=sleeper,
    )
    response = await llm.complete([LLMMessage(role="user", content="hello")])
    assert response.content == '{"ok": true}'
    assert response.prompt_tokens == 3
    assert response.completion_tokens == 4
    assert delays == [0.25]
    await client.aclose()


@pytest.mark.asyncio
async def test_scripted_provider_is_deterministic() -> None:
    llm = ScriptedLLMProvider([{"decision": "approve", "score": 1, "reasons": ["ok"], "feedback": "ok"}])
    first = await llm.complete([LLMMessage(role="user", content="one")])
    assert json.loads(first.content)["decision"] == "approve"
    with pytest.raises(LLMError):
        await llm.complete([LLMMessage(role="user", content="two")])

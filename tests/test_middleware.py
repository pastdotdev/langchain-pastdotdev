"""PastDevMemoryMiddleware inside a real create_agent graph, with a scripted model."""

from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import dataclass
from typing import Any

import httpx
import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from langchain_pastdotdev import PastDevClient, PastDevMemoryMiddleware
from langchain_pastdotdev.middleware import MEMORY_HEADER

from conftest import FakePast, error


@dataclass
class Context:
    identity: str


@dataclass
class AppContext:
    user_id: str


class RecordingModel(GenericFakeChatModel):
    """A scripted chat model that records the messages of each call."""

    seen: list[list[BaseMessage]] = []

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        self.seen.append(list(messages))
        return super()._generate(messages, *args, **kwargs)

    def bind_tools(self, tools: Any, **kwargs: Any) -> RecordingModel:
        return self


def _model(*replies: AIMessage) -> RecordingModel:
    model = RecordingModel(messages=iter(replies))
    model.seen = []
    return model


def _system_text(messages: list[BaseMessage]) -> str:
    return "\n".join(str(m.content) for m in messages if m.type == "system")


def _ask(agent: Any, text: str, **kwargs: Any) -> Any:
    return agent.invoke({"messages": [HumanMessage(content=text)]}, **kwargs)


def test_recalls_once_per_user_message_and_adds_it_to_the_system_message(
    client: PastDevClient, fake_past: FakePast
) -> None:
    @tool
    def weekday() -> str:
        """Return today's weekday."""
        return "Monday"

    model = _model(
        AIMessage(content="", tool_calls=[{"name": "weekday", "args": {}, "id": "call-1"}]),
        AIMessage(content="It is Monday; I will keep the report short."),
    )
    memory = PastDevMemoryMiddleware(client=client)
    agent = create_agent(
        model,
        tools=[weekday],
        system_prompt="You write reports.",
        middleware=[memory],
        context_schema=Context,
    )

    result = _ask(agent, "How should my report look?", context=Context(identity="ada"))
    memory.flush()

    # Two model calls (before and after the tool), one recall.
    assert len(model.seen) == 2
    recalls = fake_past.bodies("/api/v1/recall")
    assert recalls == [{"query": "How should my report look?", "identity": "ada", "limit": 10}]
    for call in model.seen:
        system = _system_text(call)
        assert system.startswith("You write reports.")
        assert MEMORY_HEADER in system
        assert "Ada prefers short weekly reports." in system
        assert '"Please keep the weekly report short." (CRM note, 2026-10-01)' in system
    # The memory is not written into the agent's state.
    assert all(MEMORY_HEADER not in str(m.content) for m in result["messages"])


def test_one_agent_serves_each_user_under_their_own_identity(
    client: PastDevClient, fake_past: FakePast
) -> None:
    model = _model(AIMessage(content="Hello."), AIMessage(content="Hello."))
    memory = PastDevMemoryMiddleware(client=client)
    agent = create_agent(model, middleware=[memory], context_schema=Context)

    _ask(agent, "Hi", context=Context(identity="ada"))
    _ask(agent, "Hi", context=Context(identity="bob"))
    memory.flush()

    assert [b["identity"] for b in fake_past.bodies("/api/v1/recall")] == ["ada", "bob"]
    assert [b["identity"] for b in fake_past.bodies("/api/v1/ingest")] == ["ada", "bob"]


def test_identity_can_come_from_another_context_field_or_be_fixed(
    client: PastDevClient, fake_past: FakePast
) -> None:
    model = _model(AIMessage(content="Hello."))
    by_field = PastDevMemoryMiddleware(lambda context: context.user_id, client=client)
    agent = create_agent(model, middleware=[by_field], context_schema=AppContext)
    _ask(agent, "Hi", context=AppContext(user_id="user-42"))
    by_field.flush()

    fixed = PastDevMemoryMiddleware("ada", client=client)
    create_agent(_model(AIMessage(content="Hello.")), middleware=[fixed]).invoke(
        {"messages": [HumanMessage(content="Hi")]}
    )
    fixed.flush()

    assert [b["identity"] for b in fake_past.bodies("/api/v1/recall")] == ["user-42", "ada"]


def test_a_dict_context_works(client: PastDevClient, fake_past: FakePast) -> None:
    memory = PastDevMemoryMiddleware(client=client)
    agent = create_agent(_model(AIMessage(content="Hello.")), middleware=[memory])

    _ask(agent, "Hi", context={"identity": "ada"})
    memory.flush()

    assert fake_past.bodies("/api/v1/recall")[0]["identity"] == "ada"


def test_a_run_with_no_identity_gets_no_memory_and_is_not_ingested(
    client: PastDevClient, fake_past: FakePast
) -> None:
    memory = PastDevMemoryMiddleware(client=client)
    agent = create_agent(_model(AIMessage(content="Hello.")), middleware=[memory])

    result = _ask(agent, "Hi")
    memory.flush()

    assert result["messages"][-1].content == "Hello."
    assert fake_past.requests == []


def test_the_answer_does_not_wait_for_the_ingest(
    client: PastDevClient, fake_past: FakePast
) -> None:
    release = threading.Event()

    def slow_ingest(request: httpx.Request) -> httpx.Response:
        release.wait(5)
        return httpx.Response(202, json={"sourceId": "x", "status": "queued"})

    fake_past.on("POST", "/api/v1/ingest", slow_ingest)
    memory = PastDevMemoryMiddleware("ada", client=client)
    agent = create_agent(_model(AIMessage(content="Hello.")), middleware=[memory])

    result = _ask(agent, "Hi")

    # The agent answered while the ingest is still blocked.
    assert result["messages"][-1].content == "Hello."
    assert memory.flush(timeout=0.05) is False
    release.set()
    assert memory.flush(timeout=5) is True
    assert len(fake_past.bodies("/api/v1/ingest")) == 1


def test_ingests_the_turn_as_plain_text_with_the_thread_id(
    client: PastDevClient, fake_past: FakePast
) -> None:
    @tool
    def weekday() -> str:
        """Return today's weekday."""
        return "Monday"

    model = _model(
        AIMessage(content="", tool_calls=[{"name": "weekday", "args": {}, "id": "call-1"}]),
        AIMessage(content="It is Monday."),
    )
    memory = PastDevMemoryMiddleware(
        client=client, audience="ada-only", metadata={"app": "reports"}
    )
    agent = create_agent(
        model,
        tools=[weekday],
        middleware=[memory],
        context_schema=Context,
        checkpointer=InMemorySaver(),
    )

    _ask(
        agent,
        "What day is it?",
        context=Context(identity="ada"),
        config={"configurable": {"thread_id": "thread-7"}},
    )
    memory.flush()

    [body] = fake_past.bodies("/api/v1/ingest")
    assert body["content"] == "User: What day is it?\n\nAssistant: It is Monday."
    assert body["identity"] == "ada"
    assert body["audience"] == "ada-only"
    assert body["metadata"] == {"app": "reports", "thread_id": "thread-7"}
    assert body["id"].startswith("langchain-")
    assert body["timestamp"].endswith("+00:00")


def test_the_same_turn_in_two_threads_is_two_data_points(
    client: PastDevClient, fake_past: FakePast
) -> None:
    memory = PastDevMemoryMiddleware("ada", client=client)
    agent = create_agent(
        _model(AIMessage(content="Hello."), AIMessage(content="Hello.")),
        middleware=[memory],
        checkpointer=InMemorySaver(),
    )

    _ask(agent, "Hi", config={"configurable": {"thread_id": "a"}})
    _ask(agent, "Hi", config={"configurable": {"thread_id": "b"}})
    memory.flush()

    first, second = (b["id"] for b in fake_past.bodies("/api/v1/ingest"))
    assert first != second


def test_a_past_dev_failure_never_stops_the_agent(
    client: PastDevClient, fake_past: FakePast
) -> None:
    fake_past.on("POST", "/api/v1/recall", lambda request: error(402, "out-of-credits"))
    fake_past.on("POST", "/api/v1/ingest", lambda request: error(402, "out-of-credits"))
    model = _model(AIMessage(content="Hello."))
    memory = PastDevMemoryMiddleware("ada", client=client)
    agent = create_agent(model, middleware=[memory])

    result = _ask(agent, "Hi")
    memory.flush()

    assert result["messages"][-1].content == "Hello."
    assert MEMORY_HEADER not in _system_text(model.seen[0])
    assert fake_past.paths() == ["POST /api/v1/recall", "POST /api/v1/ingest"]


def test_no_results_adds_nothing(client: PastDevClient, fake_past: FakePast) -> None:
    fake_past.on(
        "POST",
        "/api/v1/recall",
        lambda request: httpx.Response(200, json={"asOf": "x", "results": []}),
    )
    model = _model(AIMessage(content="Hello."))
    agent = create_agent(model, middleware=[PastDevMemoryMiddleware("ada", client=client)])

    _ask(agent, "Hi")

    assert _system_text(model.seen[0]) == ""


def test_recall_and_ingest_can_each_be_turned_off(
    client: PastDevClient, fake_past: FakePast
) -> None:
    model = _model(AIMessage(content="Hello."))
    agent = create_agent(
        model,
        middleware=[PastDevMemoryMiddleware("ada", client=client, recall=False, ingest=False)],
    )

    _ask(agent, "Hi")

    assert fake_past.requests == []


def test_background_can_be_turned_off(client: PastDevClient, fake_past: FakePast) -> None:
    agent = create_agent(
        _model(AIMessage(content="Hello.")),
        middleware=[PastDevMemoryMiddleware("ada", client=client, background=False)],
    )

    _ask(agent, "Hi")

    # Sent before invoke returned, with no flush.
    assert len(fake_past.bodies("/api/v1/ingest")) == 1


def test_async_run_recalls_and_ingests(client: PastDevClient, fake_past: FakePast) -> None:
    memory = PastDevMemoryMiddleware(client=client)
    agent = create_agent(
        _model(AIMessage(content="Hello.")), middleware=[memory], context_schema=Context
    )

    asyncio.run(
        agent.ainvoke(
            {"messages": [HumanMessage(content="Hi")]}, context=Context(identity="ada")
        )
    )
    memory.flush()

    assert fake_past.paths() == ["POST /api/v1/recall", "POST /api/v1/ingest"]
    assert json.loads(fake_past.requests[1].content)["content"] == "User: Hi\n\nAssistant: Hello."


def test_a_fixed_identity_is_checked() -> None:
    with pytest.raises(ValueError):
        PastDevMemoryMiddleware(" ", api_key="past_sk_x")

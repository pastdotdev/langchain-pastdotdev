"""PastDevRetriever, PastDevRecallTool and PastDevIngestTool against the fake API."""

from __future__ import annotations

import asyncio

import pytest

from langchain_pastdotdev import (
    PastDevClient,
    PastDevIngestTool,
    PastDevRecallTool,
    PastDevRetriever,
)

from conftest import FakePast, error


def test_retriever_returns_one_document_per_memory(
    client: PastDevClient, fake_past: FakePast
) -> None:
    retriever = PastDevRetriever(identity="ada", client=client, limit=5, level="high")

    docs = retriever.invoke("reports")

    assert fake_past.bodies("/api/v1/recall") == [
        {"query": "reports", "identity": "ada", "limit": 5, "level": "high"}
    ]
    assert [d.page_content for d in docs] == [
        "Ada prefers short weekly reports.",
        "Ada wanted daily reports.",
    ]
    first, second = docs
    assert first.id == "7d4c2f9e-1111-4c1a-9a55-000000000001"
    assert first.metadata["rank"] == 1
    assert first.metadata["sources"][0]["source_id"] == "crm-note-17"
    assert first.metadata["sources"][0]["excerpts"] == ["Please keep the weekly report short."]
    assert "superseded_at" not in first.metadata
    assert second.metadata["superseded_at"] == "2026-10-01T09:30:00Z"


def test_retriever_async(client: PastDevClient, fake_past: FakePast) -> None:
    retriever = PastDevRetriever(identity="ada", client=client)

    docs = asyncio.run(retriever.ainvoke("reports"))

    assert len(docs) == 2


def test_retriever_checks_the_identity(client: PastDevClient) -> None:
    with pytest.raises(ValueError):
        PastDevRetriever(identity="", client=client)


def test_retriever_takes_the_identity_on_each_call(
    client: PastDevClient, fake_past: FakePast
) -> None:
    retriever = PastDevRetriever(client=client)

    retriever.invoke("reports", identity="ada")
    retriever.invoke("reports", identity="bob")
    with pytest.raises(ValueError):
        retriever.invoke("reports")

    assert [b["identity"] for b in fake_past.bodies("/api/v1/recall")] == ["ada", "bob"]


def test_recall_tool_takes_only_a_query(client: PastDevClient, fake_past: FakePast) -> None:
    recall = PastDevRecallTool(identity="ada", client=client)

    assert set(recall.tool_call_schema.model_json_schema()["properties"]) == {"query"}
    text = recall.invoke({"query": "reports"})

    assert text.startswith("past dev recalled 2 memories")
    assert "(superseded on 2026-10-01)" in text
    assert fake_past.bodies("/api/v1/recall")[0]["identity"] == "ada"


def test_recall_tool_tells_the_model_not_to_retry_a_refusal(
    client: PastDevClient, fake_past: FakePast
) -> None:
    fake_past.on("POST", "/api/v1/recall", lambda request: error(402, "out-of-credits"))
    recall = PastDevRecallTool(identity="ada", client=client)

    text = recall.invoke({"query": "reports"})

    assert "out-of-credits" in text and "Do not retry" in text


def test_ingest_tool_takes_only_content(client: PastDevClient, fake_past: FakePast) -> None:
    ingest = PastDevIngestTool(identity="ada", client=client, audience="ada-only", label="note")

    assert set(ingest.tool_call_schema.model_json_schema()["properties"]) == {"content"}
    text = ingest.invoke({"content": "Ada moved the report to Fridays."})

    [body] = fake_past.bodies("/api/v1/ingest")
    assert body["identity"] == "ada"
    assert body["audience"] == "ada-only"
    assert body["label"] == "note"
    assert body["id"].startswith("langchain-")
    assert text.startswith("Ingested into past dev")


def test_ingest_tool_uses_a_stable_id_per_identity_and_content(
    client: PastDevClient, fake_past: FakePast
) -> None:
    PastDevIngestTool(identity="ada", client=client).invoke({"content": "same words"})
    PastDevIngestTool(identity="ada", client=client).invoke({"content": "same words"})
    PastDevIngestTool(identity="bob", client=client).invoke({"content": "same words"})

    ids = [b["id"] for b in fake_past.bodies("/api/v1/ingest")]
    assert ids[0] == ids[1] != ids[2]


def test_tools_without_an_identity_refuse_outside_an_agent(
    client: PastDevClient, fake_past: FakePast
) -> None:
    text = PastDevRecallTool(client=client).invoke({"query": "reports"})

    assert "no identity" in text and "Do not retry" in text
    assert fake_past.requests == []


def test_tools_read_the_identity_from_the_run_context(
    client: PastDevClient, fake_past: FakePast
) -> None:
    from dataclasses import dataclass

    from langchain.agents import create_agent
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage, HumanMessage

    @dataclass
    class Context:
        identity: str

    class ToolModel(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):  # type: ignore[no-untyped-def]
            return self

    def model() -> ToolModel:
        return ToolModel(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "past_dev_recall", "args": {"query": "reports"}, "id": "c1"},
                            {"name": "past_dev_ingest", "args": {"content": "Fridays."}, "id": "c2"},
                        ],
                    ),
                    AIMessage(content="Done."),
                ]
            )
        )

    tools = [PastDevRecallTool(client=client), PastDevIngestTool(client=client)]
    for user in ("ada", "bob"):
        create_agent(model(), tools=tools, context_schema=Context).invoke(
            {"messages": [HumanMessage(content="Remember Fridays.")]},
            context=Context(identity=user),
        )

    assert [b["identity"] for b in fake_past.bodies("/api/v1/recall")] == ["ada", "bob"]
    assert [b["identity"] for b in fake_past.bodies("/api/v1/ingest")] == ["ada", "bob"]

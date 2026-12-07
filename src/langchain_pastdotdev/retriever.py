"""past dev Recall as a LangChain retriever."""

from __future__ import annotations

import asyncio
from typing import Any

from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field, PrivateAttr, SecretStr, field_validator

from langchain_pastdotdev._common import check_identity, clamp_limit, make_client
from langchain_pastdotdev.client import PastDevClient, RecallLevel


class PastDevRetriever(BaseRetriever):
    """Recall memories from past dev as ``Document`` objects.

    Each document is one memory: ``page_content`` is the memory and the
    metadata holds its ``id``, ``rank``, ``occurred_at`` (ISO 8601),
    ``superseded_at`` when a later memory replaced it, and ``sources``, the
    data points it came from with their quotations.

    Args:
        identity: The past dev identity that recalls answer as. Set by your
            code. Leave it out to give it on each call instead:
            ``retriever.invoke(query, identity=user.id)``.
        api_key: A project API key; defaults to ``PAST_API_KEY``.
        api_host: Defaults to ``PAST_API_HOST``, else ``https://api.past.dev``.
        client: A ready :class:`PastDevClient`, instead of a key and a host.
        limit: The most memories returned (1 to 200).
        level: The evidence budget: ``low``, ``medium``, ``high`` or ``extra-high``.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    identity: str | None = None
    api_key: SecretStr | None = Field(default=None, exclude=True, repr=False)
    api_host: str | None = None
    client: PastDevClient | None = Field(default=None, exclude=True, repr=False)
    limit: int = Field(default=10, ge=1, le=200)
    level: RecallLevel | None = None

    _client: PastDevClient = PrivateAttr()

    @field_validator("identity")
    @classmethod
    def _valid_identity(cls, value: str | None) -> str | None:
        return None if value is None else check_identity(value)

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        self._client = make_client(self.client, self.api_key, self.api_host)

    def _identity_for(self, identity: str | None) -> str:
        chosen = identity if identity is not None else self.identity
        if chosen is None:
            raise ValueError(
                "PastDevRetriever needs an identity: set identity= on the retriever "
                "or pass identity= to invoke."
            )
        return check_identity(chosen)

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
        identity: str | None = None,
    ) -> list[Document]:
        response = self._client.recall(
            query,
            identity=self._identity_for(identity),
            limit=clamp_limit(self.limit),
            level=self.level,
        )
        return [_document(result) for result in response.get("results") or []]

    async def _aget_relevant_documents(
        self,
        query: str,
        *,
        run_manager: AsyncCallbackManagerForRetrieverRun,
        identity: str | None = None,
    ) -> list[Document]:
        response = await asyncio.to_thread(
            self._client.recall,
            query,
            identity=self._identity_for(identity),
            limit=clamp_limit(self.limit),
            level=self.level,
        )
        return [_document(result) for result in response.get("results") or []]


def _document(result: dict[str, Any]) -> Document:
    artifact = result.get("artifact") or {}
    metadata: dict[str, Any] = {
        "id": result.get("id"),
        "rank": result.get("rank"),
        "occurred_at": result.get("occurredAt"),
        "sources": [
            {
                "source_id": source.get("sourceId"),
                "occurred_at": source.get("occurredAt"),
                "label": source.get("label"),
                "excerpts": list(source.get("excerpts") or []),
                "metadata": source.get("metadata"),
            }
            for source in result.get("sources") or []
        ],
    }
    if artifact.get("supersededAt"):
        metadata["superseded_at"] = artifact["supersededAt"]
    return Document(id=result.get("id"), page_content=result.get("content") or "", metadata=metadata)

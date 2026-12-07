"""past dev Recall and Ingest as LangChain tools.

The model gives only the query or the content. The identity comes from your
code: from the run's context (the default, so one agent serves every user),
from a function of that context, or fixed when you build the tool. The model
never chooses whose memory it reads or writes.
"""

from __future__ import annotations

from typing import Annotated, Any

from langchain_core.tools import BaseTool, InjectedToolArg
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, SecretStr, field_validator

from langchain_pastdotdev._common import (
    IdentityResolver,
    check_identity_setting,
    clamp_limit,
    describe_error,
    format_recall,
    make_client,
    resolve_identity,
    source_id_for,
)
from langchain_pastdotdev.client import PastDevClient, PastDevError, RecallLevel

# The agent's tool node puts the run's ToolRuntime in an argument named
# "runtime". It is hidden from the model.
_Runtime = Annotated[Any, InjectedToolArg]

_NO_IDENTITY = (
    "past dev has no identity for this run, so it was not called. "
    "Do not retry this call."
)


class PastDevRecallInput(BaseModel):
    query: str = Field(
        ...,
        description="What to look for in memory, as a natural-language question or topic.",
    )
    runtime: _Runtime = None


class PastDevIngestInput(BaseModel):
    content: str = Field(
        ...,
        description=(
            "The facts, decisions or observations to keep, written as complete, "
            "self-contained text."
        ),
    )
    runtime: _Runtime = None


class _PastDevTool(BaseTool):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    identity: str | IdentityResolver | None = Field(default=None)
    api_key: SecretStr | None = Field(default=None, exclude=True, repr=False)
    api_host: str | None = None
    client: PastDevClient | None = Field(default=None, exclude=True, repr=False)

    _client: PastDevClient = PrivateAttr()

    @field_validator("identity")
    @classmethod
    def _valid_identity(cls, value: str | IdentityResolver | None) -> str | IdentityResolver | None:
        return check_identity_setting(value)

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        self._client = make_client(self.client, self.api_key, self.api_host)

    def _identity_for(self, runtime: Any) -> str | None:
        try:
            return resolve_identity(self.identity, getattr(runtime, "context", None))
        except (ValueError, AttributeError, KeyError, TypeError):
            return None


class PastDevRecallTool(_PastDevTool):
    """Recall what past dev remembers, as the run's identity.

    Args:
        identity: Leave it out to read the ``identity`` field of the run's
            context, give a function of the context, or give a fixed string.
        api_key: A project API key; defaults to ``PAST_API_KEY``.
        api_host: Defaults to ``PAST_API_HOST``, else ``https://api.past.dev``.
        client: A ready :class:`PastDevClient`, instead of a key and a host.
        limit: The most memories returned (1 to 200).
        level: The evidence budget: ``low``, ``medium``, ``high`` or ``extra-high``.
    """

    name: str = "past_dev_recall"
    description: str = (
        "Recall memories from past dev: earlier facts, decisions, preferences and "
        "events about the current user. Returns the most relevant memories with "
        "their dates and quotations from their sources."
    )
    args_schema: type[BaseModel] = PastDevRecallInput
    limit: int = Field(default=10, ge=1, le=200)
    level: RecallLevel | None = None

    def _run(self, query: str, runtime: Any = None, **kwargs: Any) -> str:
        if not query or not query.strip():
            return "past dev Recall needs a query."
        identity = self._identity_for(runtime)
        if identity is None:
            return _NO_IDENTITY
        try:
            response = self._client.recall(
                query, identity=identity, limit=clamp_limit(self.limit), level=self.level
            )
        except PastDevError as error:
            return describe_error(error, "Recall")
        return format_recall(response)


class PastDevIngestTool(_PastDevTool):
    """Ingest new information into past dev, as the run's identity.

    Args:
        identity: Leave it out to read the ``identity`` field of the run's
            context, give a function of the context, or give a fixed string.
        api_key: A project API key; defaults to ``PAST_API_KEY``.
        api_host: Defaults to ``PAST_API_HOST``, else ``https://api.past.dev``.
        client: A ready :class:`PastDevClient`, instead of a key and a host.
        audience: An audience slug. Omit it and every identity in the project
            can recall what is ingested.
        label: An optional short title stored with each data point.
        metadata: Optional JSON stored with each data point.
    """

    name: str = "past_dev_ingest"
    description: str = (
        "Ingest information into past dev so it can be recalled later: facts, "
        "decisions, preferences or outcomes worth keeping about the current user. "
        "Send complete, self-contained text."
    )
    args_schema: type[BaseModel] = PastDevIngestInput
    audience: str | None = None
    label: str | None = None
    metadata: dict[str, Any] | None = None

    def _run(self, content: str, runtime: Any = None, **kwargs: Any) -> str:
        if not content or not content.strip():
            return "past dev Ingest needs content."
        identity = self._identity_for(runtime)
        if identity is None:
            return _NO_IDENTITY
        try:
            receipt = self._client.ingest(
                content,
                identity=identity,
                id=source_id_for(identity, content),
                audience=self.audience,
                label=self.label,
                metadata=self.metadata,
            )
        except PastDevError as error:
            return describe_error(error, "Ingest")
        if receipt.get("unchanged"):
            return f"past dev already has this content (source id {receipt.get('sourceId')})."
        return (
            f"Ingested into past dev (source id {receipt.get('sourceId')}, "
            f"status {receipt.get('status')}). It can be recalled once processing completes."
        )

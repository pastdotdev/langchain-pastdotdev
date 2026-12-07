"""past dev as long-term memory for ``create_agent`` agents.

``PastDevMemoryMiddleware`` does two things for the person the agent talks to
in each run:

- Before each model call it recalls what past dev holds for the person's
  latest message and adds it to the system message. The recall is made once
  per user message, not again for each tool step, and it is never written into
  the agent's state, so the conversation history stays as it was.
- When the agent finishes it ingests the turn (the person's message and the
  agent's final answer, as plain text) so later runs can recall it. Tool calls
  and tool results are not sent. By default the turn is sent on a background
  thread, so the agent's answer does not wait for it.

The identity comes from the run, so one agent serves every user: by default
the ``identity`` field of the context you pass to ``invoke``. A past dev
failure never stops the agent: the model is called without memory and the
turn is not ingested, and the error goes to this module's logger.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from typing import Any

from langchain.agents.middleware import AgentMiddleware, AgentState, ModelRequest
from langchain.agents.middleware.types import ModelResponse
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.config import get_config
from langgraph.runtime import Runtime
from pydantic import SecretStr

from langchain_pastdotdev._common import (
    IdentityResolver,
    check_identity_setting,
    clamp_limit,
    format_recall,
    make_client,
    resolve_identity,
    source_id_for,
)
from langchain_pastdotdev.client import PastDevClient, PastDevError, RecallLevel

logger = logging.getLogger(__name__)

_CACHE_SIZE = 256

MEMORY_HEADER = "Memory from past dev (earlier facts about this user, with dates):"


def _text(message: AnyMessage) -> str:
    """The plain text of a message, without tool calls or images."""
    content = message.content
    if isinstance(content, str):
        return content.strip()
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "\n".join(p for p in parts if p).strip()


def _last_human(messages: list[AnyMessage]) -> tuple[int, HumanMessage] | None:
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, HumanMessage):
            return index, message
    return None


def _turn_text(messages: list[AnyMessage]) -> str | None:
    """The latest turn as text: the person's message and the final answer."""
    found = _last_human(messages)
    if found is None:
        return None
    index, human = found
    question = _text(human)
    answer = ""
    for message in reversed(messages[index + 1 :]):
        if isinstance(message, AIMessage) and not message.tool_calls:
            answer = _text(message)
            break
    if not question or not answer:
        return None
    return f"User: {question}\n\nAssistant: {answer}"


def _with_memory(system: SystemMessage | None, memory: str) -> SystemMessage:
    block = f"{MEMORY_HEADER}\n{memory}"
    if system is None:
        return SystemMessage(content=block)
    if isinstance(system.content, str):
        return SystemMessage(content=f"{system.content}\n\n{block}")
    return SystemMessage(content=[*system.content, {"type": "text", "text": block}])


def _thread_id() -> str | None:
    """The run's ``thread_id`` from its config, when the run has one."""
    try:
        configurable = get_config().get("configurable") or {}
    except RuntimeError:
        return None
    value = configurable.get("thread_id")
    return None if value is None else str(value)


class PastDevMemoryMiddleware(AgentMiddleware):
    """Long-term memory from past dev for a ``create_agent`` agent.

    Args:
        identity: Who the agent talks to in a run: the reader that recalls
            answer as, and the author of what is ingested. Leave it out to read
            the ``identity`` field of the run's context (``context=`` of
            ``invoke``, typed by ``create_agent(context_schema=...)``). Give a
            function to read another field, for example
            ``lambda context: context.user_id``. Give a string to fix one
            identity for every run. The model never chooses it. A run with no
            identity gets no memory and is not ingested.
        api_key: A project API key (``past_sk_...``). Read from
            ``PAST_API_KEY`` when omitted.
        api_host: Read from ``PAST_API_HOST`` when omitted, else
            ``https://api.past.dev``.
        client: A ready :class:`PastDevClient`, instead of a key and a host.
        recall: Add recalled memory to each model call. Default ``True``.
        ingest: Ingest each finished turn. Default ``True``.
        background: Send the turn on a background thread, so the answer does
            not wait for it. Default ``True``. Python waits for turns still
            being sent before the process exits; :meth:`flush` waits for them
            at any other point.
        limit: The most memories one recall returns (1 to 200).
        level: The recall's evidence budget: ``low``, ``medium``, ``high``
            or ``extra-high``. Omit it for past dev's default.
        audience: The audience slug ingested turns are stored under. Omit it
            and every identity in the project can recall them.
        metadata: Optional JSON stored with each ingested turn. The run's
            ``thread_id`` is added to it when the run has one.
    """

    def __init__(
        self,
        identity: str | IdentityResolver | None = None,
        *,
        api_key: SecretStr | str | None = None,
        api_host: str | None = None,
        client: PastDevClient | None = None,
        recall: bool = True,
        ingest: bool = True,
        background: bool = True,
        limit: int = 10,
        level: RecallLevel | None = None,
        audience: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.identity = check_identity_setting(identity)
        self.recall_enabled = recall
        self.ingest_enabled = ingest
        self.background = background
        self.limit = clamp_limit(limit)
        self.level = level
        self.audience = audience
        self.metadata = metadata
        self.client = make_client(client, api_key, api_host)
        self._recalled: OrderedDict[tuple[str, str], str | None] = OrderedDict()
        self._lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = None
        self._pending: set[Future[None]] = set()

    def _identity_for(self, runtime: Runtime[Any] | None) -> str | None:
        context = getattr(runtime, "context", None)
        try:
            identity = resolve_identity(self.identity, context)
        except (ValueError, AttributeError, KeyError, TypeError) as error:
            logger.warning("past dev has no valid identity for this run: %s", error)
            return None
        if identity is None:
            logger.warning(
                "past dev has no identity for this run; it runs without memory. "
                "Pass context={'identity': ...} or set identity= on the middleware."
            )
        return identity

    # -- recall -------------------------------------------------------------

    def _memory_for(self, identity: str, messages: list[AnyMessage]) -> str | None:
        """The recall text for the latest user message, once per message."""
        found = _last_human(messages)
        if found is None:
            return None
        human = found[1]
        query = _text(human)
        if not query:
            return None
        key = (identity, human.id or query)
        with self._lock:
            if key in self._recalled:
                self._recalled.move_to_end(key)
                return self._recalled[key]
        try:
            response = self.client.recall(
                query, identity=identity, limit=self.limit, level=self.level
            )
            memory = format_recall(response) if response.get("results") else None
        except PastDevError as error:
            logger.warning("past dev recall failed; the model runs without memory: %s", error)
            return None
        with self._lock:
            self._recalled[key] = memory
            while len(self._recalled) > _CACHE_SIZE:
                self._recalled.popitem(last=False)
        return memory

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        if self.recall_enabled:
            identity = self._identity_for(request.runtime)
            memory = self._memory_for(identity, request.messages) if identity else None
            if memory:
                request = request.override(
                    system_message=_with_memory(request.system_message, memory)
                )
        return handler(request)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        if self.recall_enabled:
            identity = self._identity_for(request.runtime)
            memory = (
                await asyncio.to_thread(self._memory_for, identity, request.messages)
                if identity
                else None
            )
            if memory:
                request = request.override(
                    system_message=_with_memory(request.system_message, memory)
                )
        return await handler(request)

    # -- ingest -------------------------------------------------------------

    def _ingest(self, identity: str, text: str, thread_id: str | None) -> None:
        metadata = dict(self.metadata or {})
        if thread_id is not None:
            metadata["thread_id"] = thread_id
        try:
            self.client.ingest(
                text,
                identity=identity,
                id=source_id_for(identity, text, thread_id),
                timestamp=datetime.now(timezone.utc),
                audience=self.audience,
                metadata=metadata or None,
            )
        except PastDevError as error:
            logger.warning("past dev ingest failed; this turn is not kept: %s", error)
        except Exception:  # a background thread must never die silently
            logger.exception("past dev ingest failed; this turn is not kept")

    def _submit(self, identity: str, text: str, thread_id: str | None) -> None:
        with self._lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=2, thread_name_prefix="pastdotdev-ingest"
                )
            future = self._executor.submit(self._ingest, identity, text, thread_id)
            self._pending.add(future)
        future.add_done_callback(self._forget)

    def _forget(self, future: Future[None]) -> None:
        with self._lock:
            self._pending.discard(future)

    def _prepare_turn(
        self, state: AgentState, runtime: Runtime[Any]
    ) -> tuple[str, str, str | None] | None:
        if not self.ingest_enabled:
            return None
        text = _turn_text(state["messages"])
        if text is None:
            return None
        identity = self._identity_for(runtime)
        if identity is None:
            return None
        return identity, text, _thread_id()

    def after_agent(self, state: AgentState, runtime: Runtime[Any]) -> dict[str, Any] | None:
        turn = self._prepare_turn(state, runtime)
        if turn is not None:
            if self.background:
                self._submit(*turn)
            else:
                self._ingest(*turn)
        return None

    async def aafter_agent(
        self, state: AgentState, runtime: Runtime[Any]
    ) -> dict[str, Any] | None:
        turn = self._prepare_turn(state, runtime)
        if turn is not None:
            if self.background:
                self._submit(*turn)
            else:
                await asyncio.to_thread(self._ingest, *turn)
        return None

    def flush(self, timeout: float | None = None) -> bool:
        """Wait until every turn sent in the background is done.

        Returns ``False`` if ``timeout`` (seconds) ran out first.
        """
        with self._lock:
            pending = set(self._pending)
        if not pending:
            return True
        _, not_done = wait(pending, timeout=timeout)
        return not not_done

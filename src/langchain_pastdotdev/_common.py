"""Helpers shared by the middleware, the retriever and the tools."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from pydantic import SecretStr

from langchain_pastdotdev.client import PastDevClient, PastDevError

MAX_IDENTITY_LENGTH = 200
RECALL_LIMIT_MAX = 200

_FRACTION = re.compile(r"(\.\d{6})\d+")


def check_identity(identity: str) -> str:
    """Return the identity, or raise ``ValueError`` if past dev would refuse it."""
    if not identity or not identity.strip():
        raise ValueError("past dev needs an identity: the id of the person the memory is about.")
    if len(identity) > MAX_IDENTITY_LENGTH:
        raise ValueError(f"A past dev identity is at most {MAX_IDENTITY_LENGTH} characters.")
    return identity


IdentityResolver = Callable[[Any], "str | None"]
"""A function that reads the identity from the run's ``runtime.context``."""


def check_identity_setting(identity: str | IdentityResolver | None) -> str | IdentityResolver | None:
    """Check a fixed identity now; a resolver or ``None`` is checked at each run."""
    if isinstance(identity, str):
        return check_identity(identity)
    if identity is not None and not callable(identity):
        raise TypeError("identity must be a string, a function of the run's context, or None.")
    return identity


def resolve_identity(identity: str | IdentityResolver | None, context: Any) -> str | None:
    """The identity for one run, or ``None`` when the run gives none.

    A string is fixed. A function gets the run's ``runtime.context``. ``None``
    reads the ``identity`` field of the context (a dataclass, a Pydantic model,
    a TypedDict or a plain dict).
    """
    if isinstance(identity, str):
        return identity
    if callable(identity):
        value = identity(context)
    elif isinstance(context, dict):
        value = context.get("identity")
    else:
        value = getattr(context, "identity", None)
    if value is None:
        return None
    return check_identity(str(value))


def make_client(
    client: PastDevClient | None, api_key: SecretStr | str | None, api_host: str | None
) -> PastDevClient:
    if client is not None:
        return client
    key = api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key
    return PastDevClient(api_key=key, api_host=api_host)


def source_id_for(identity: str, content: str, thread_id: str | None = None) -> str:
    """A stable source id for one piece of content from one identity.

    The same content from the same identity (in the same thread, when one is
    given) gets the same id, so a repeated ingest is recognized as unchanged
    and costs nothing. Two identities that send the same words keep two
    separate data points, and so do two threads.
    """
    key = f"{identity}\x00{content}" if thread_id is None else f"{identity}\x00{thread_id}\x00{content}"
    digest = hashlib.sha256(key.encode()).hexdigest()
    return f"langchain-{digest}"


def clamp_limit(limit: int) -> int:
    return max(1, min(int(limit), RECALL_LIMIT_MAX))


def parse_datetime(value: str | None) -> datetime | None:
    """Parse an API date-time (ISO 8601, ``Z`` suffix, up to 7 decimals)."""
    if not value:
        return None
    text = _FRACTION.sub(r"\1", value.replace("Z", "+00:00"))
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def format_recall(response: dict[str, Any]) -> str:
    """Render a recall response as text for a model to read."""
    results = response.get("results") or []
    if not results:
        return "past dev found no relevant memories."
    lines = [f"past dev recalled {len(results)} memories, most relevant first:"]
    for result in results:
        date = (result.get("occurredAt") or "")[:10]
        artifact = result.get("artifact") or {}
        superseded = artifact.get("supersededAt")
        head = f"{result.get('rank', '?')}. [{date}] {result.get('content', '').strip()}"
        if superseded:
            head += f" (superseded on {superseded[:10]})"
        lines.append(head)
        for source in result.get("sources") or []:
            name = source.get("label") or source.get("sourceId")
            for excerpt in source.get("excerpts") or []:
                lines.append(f'   - "{excerpt}" ({name}, {(source.get("occurredAt") or "")[:10]})')
    return "\n".join(lines)


def describe_error(error: PastDevError, operation: str) -> str:
    """A short text for a model, which says when a retry is pointless."""
    text = f"past dev {operation} failed: {error}."
    if error.status in (400, 401, 402, 403, 404, 409, 413) or error.code.endswith("-cap-reached"):
        text += " Do not retry this call."
    return text

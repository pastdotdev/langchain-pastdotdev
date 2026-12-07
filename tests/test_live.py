"""One round trip against the real past dev API.

Skipped unless PAST_API_KEY is set (PAST_API_HOST is optional). It spends a
few credits: one small Ingest and one Recall. The connection check and the
deletion are free.
"""

from __future__ import annotations

import os
import uuid

import pytest

from langchain_pastdotdev import PastDevClient, PastDevIngestTool, PastDevRetriever
from langchain_pastdotdev._common import source_id_for

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.environ.get("PAST_API_KEY"), reason="PAST_API_KEY is not set"),
]

SMOKE_IDENTITY = "langchain-pastdotdev-smoke"


def test_ingest_recall_and_delete_against_the_real_api() -> None:
    with PastDevClient() as client:
        client.check_connection()

        content = f"Smoke test {uuid.uuid4().hex[:8]}: the test color is teal."
        text = PastDevIngestTool(identity=SMOKE_IDENTITY, client=client).invoke(
            {"content": content}
        )
        assert text.startswith("Ingested into past dev")

        # Processing is asynchronous, so the new data point may not be readable
        # yet; the call itself must succeed and return documents.
        docs = PastDevRetriever(identity=SMOKE_IDENTITY, client=client, limit=3).invoke(
            "What is the test color?"
        )
        assert all(d.page_content for d in docs)

        client.delete_data_point(source_id_for(SMOKE_IDENTITY, content))

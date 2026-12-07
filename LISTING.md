# Listing past dev in the LangChain docs

LangChain lists a third-party package through an issue form, not a pull
request ([Contributing integrations](https://docs.langchain.com/oss/contributing/integrations-langchain)).
A maintainer applies the label `integration-run`, and a bot opens the pull
request that adds a row to `scripts/data/integration_external_docs.yaml`.
One issue names one component type, so the package gets three issues, sent
one after the other. Send them only after `langchain-pastdotdev` is on PyPI
([PUBLISHING.md](PUBLISHING.md)).

Form: https://github.com/langchain-ai/docs/issues/new?template=06-integration-submission.yml

## Issue 1: the middleware

| Field | Value |
| :- | :- |
| Display or class name | `PastDevMemoryMiddleware` |
| Language | Python |
| Component type | middleware |
| PyPI package name | `langchain-pastdotdev` |
| npm package name | (empty) |
| Docs URL | `https://github.com/pastdotdev/langchain-pastdotdev#readme` |
| Source repository | `pastdotdev/langchain-pastdotdev` |

**Short provider description**

```
Long-term memory for create_agent agents from past.dev: recalls before each model call and ingests each finished turn, with dated sources for every memory. No extra LLM calls in the agent.
```

**Capability flags**: leave empty.

## Issue 2: the retriever

| Field | Value |
| :- | :- |
| Display or class name | `PastDevRetriever` |
| Language | Python |
| Component type | retrievers |
| PyPI package name | `langchain-pastdotdev` |
| Docs URL | `https://github.com/pastdotdev/langchain-pastdotdev#use-pastdev-as-a-retriever` |
| Source repository | `pastdotdev/langchain-pastdotdev` |

**Short provider description**

```
Recalls memories from past.dev, a long-term memory API for AI agents, as Documents: one per memory, with its date, rank and the source quotations it came from.
```

## Issue 3: the tools

| Field | Value |
| :- | :- |
| Display or class name | `PastDevRecallTool` |
| Language | Python |
| Component type | tools |
| PyPI package name | `langchain-pastdotdev` |
| Docs URL | `https://github.com/pastdotdev/langchain-pastdotdev#use-pastdev-as-agent-tools` |
| Source repository | `pastdotdev/langchain-pastdotdev` |

**Short provider description**

```
Recall and Ingest tools for past.dev, a long-term memory API for AI agents. The model gives only the query or the content; the app fixes the identity.
```

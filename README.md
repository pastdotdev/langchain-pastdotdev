# langchain-pastdotdev

past.dev is a long-term memory API for AI agents. This package connects it to
[LangChain](https://www.langchain.com): your agents keep what they learn in
past.dev and recall it in later runs, with the date and the source of every
memory.

It gives you three ways to use past.dev:

- **`PastDevMemoryMiddleware`**: memory for a `create_agent` agent. Before
  each model call it recalls what past.dev holds for the person's latest
  message and adds it to the system message. When the agent finishes, it
  ingests the turn in the background. One agent serves every user: the
  identity comes from each run's context.
- **`PastDevRetriever`**: a retriever that returns one `Document` per memory,
  for your own chains and RAG pipelines.
- **`PastDevRecallTool`** and **`PastDevIngestTool`**: tools that an agent
  calls when it decides to. The model gives only the query or the content.

[Website](https://past.dev) ·
[Quickstart](https://past.dev/docs/memory-api/quickstart) ·
[API reference](https://past.dev/docs/memory-api/api-reference)

## Install

```bash
pip install langchain-pastdotdev
```

The package needs Python 3.10 or later and LangChain 1.0 or later.

## Set the API key

Make a project API key in the past.dev console, or run
`npx -y past-dev@latest init` to make a project and its key with no account.
The key starts with `past_sk_`.

```bash
export PAST_API_KEY="past_sk_..."
```

If you run past.dev in your own cloud, also set the API host. The default is
`https://api.past.dev`.

```bash
export PAST_API_HOST="https://past.example.com"
```

You can also give `api_key=` and `api_host=` to each class, or one shared
`client=PastDevClient(...)`.

## The identity

Every Recall and every Ingest names an **identity**: the id of a person or an
account in your application, for example the user id. Recall answers as that
identity. Ingest records it as the author, and makes the identity the first
time it sees it.

**Your code sets the identity, never the model.** Build the agent once and
pass the identity with each run, in the run's
[context](https://docs.langchain.com/oss/python/langchain/runtime):

```python
from dataclasses import dataclass

@dataclass
class Context:
    identity: str

agent.invoke({"messages": [...]}, context=Context(identity=current_user.id))
```

The middleware and the tools read the `identity` field of the context by
default. If your context names it another way, give a function:
`identity=lambda context: context.user_id`. To fix one identity for every
run, give a string: `identity="user-42"`. The tools have no identity argument
for the model, so the model cannot choose whose memory it reads or writes. A
run with no identity gets no memory, is not ingested, and the tools refuse.

The identity alone does not make memory private. A memory ingested with no
`audience` is visible to every identity in the project. To keep each person's
memory private, pass an `audience` that reaches only that person, or use one
project per tenant. Make the audience first, in the console or with
`PUT /api/v1/audiences/{slug}`: an Ingest with a slug that does not exist is
refused.

## Use past.dev as agent memory

```python
from langchain.agents import create_agent
from langchain_pastdotdev import PastDevMemoryMiddleware

agent = create_agent(
    "openai:gpt-5.1",
    tools=[...],
    system_prompt="You are the customer's account manager.",
    middleware=[PastDevMemoryMiddleware()],
    context_schema=Context,
    checkpointer=checkpointer,  # optional: adds the thread id to each turn
)

agent.invoke(
    {"messages": [{"role": "user", "content": "How should my report look?"}]},
    context=Context(identity=current_user.id),
    config={"configurable": {"thread_id": conversation.id}},
)
```

What happens in a run:

1. Before the first model call, the middleware recalls with the person's
   latest message. The memories go at the end of the system message, under
   the line "Memory from past dev". The recall is made once per user message,
   not again at each tool step, and it is not written into the agent's state.
2. When the agent finishes, the middleware ingests the turn as one data
   point: `User: <message>` and `Assistant: <final answer>`. Tool calls and
   tool results are not sent. The turn goes on a background thread, so the
   answer does not wait for it. The run's `thread_id`, when it has one, goes
   into the data point's metadata. past.dev extracts the memories on its own
   side, so no extra LLM call runs in your agent.
3. If past.dev fails (no credits, a network error), the agent runs on without
   memory and the error goes to the `langchain_pastdotdev.middleware` logger.

| Argument | Default | What it does |
| :- | :- | :- |
| `identity` | the context's `identity` field | A function of the run's context, or a fixed string. |
| `api_key` | `PAST_API_KEY` | The project API key. |
| `api_host` | `PAST_API_HOST`, else `https://api.past.dev` | The API host. |
| `client` | none | A `PastDevClient` to use instead of a key and a host. |
| `recall` | `True` | Add recalled memory to each model call. |
| `ingest` | `True` | Ingest each finished turn. |
| `background` | `True` | Send each turn on a background thread. `False` sends it before the agent returns. |
| `limit` | `10` | The most memories one recall returns, at most 200. |
| `level` | past.dev's default | The evidence budget of a recall: `low`, `medium`, `high` or `extra-high`. |
| `audience` | none | An audience slug for ingested turns. Without it, a turn is visible to the whole project. |
| `metadata` | none | JSON stored with each ingested turn. The run's `thread_id` is added to it. |

Python waits for turns still being sent before the process exits. To wait at
another point, for example at the end of a serverless request, call
`middleware.flush(timeout=5)`.

## Use past.dev as a retriever

```python
from langchain_pastdotdev import PastDevRetriever

retriever = PastDevRetriever(limit=5)
docs = retriever.invoke("When does the customer want the report?", identity=current_user.id)
for doc in docs:
    print(doc.metadata["occurred_at"], doc.page_content)
```

A retriever runs outside an agent, so it has no run context: give the
identity on each call, as above, or fix it with `PastDevRetriever(identity=...)`.

Each `Document` is one memory. Its metadata holds `id`, `rank`,
`occurred_at`, `superseded_at` (only when a later memory replaced it) and
`sources`: the data points it came from, each with `source_id`,
`occurred_at`, `label`, `excerpts` and `metadata`.

## Use past.dev as agent tools

```python
from langchain.agents import create_agent
from langchain_pastdotdev import PastDevIngestTool, PastDevRecallTool

agent = create_agent(
    "openai:gpt-5.1",
    tools=[PastDevRecallTool(), PastDevIngestTool()],
    context_schema=Context,
)

agent.invoke({"messages": [...]}, context=Context(identity=current_user.id))
```

| Tool | The model gives | Other settings (in the constructor) |
| :- | :- | :- |
| `PastDevRecallTool` (`past_dev_recall`) | `query` | `identity` (the context's by default), `limit` (10), `level`, `api_key`, `api_host`, `client` |
| `PastDevIngestTool` (`past_dev_ingest`) | `content` | `identity` (the context's by default), `audience`, `label`, `metadata`, `api_key`, `api_host`, `client` |

The recall tool returns the memories as text: rank, date, content, and the
quotations from their sources. If a memory was superseded by a later
statement, the text says so. The ingest tool gives each piece of content a
stable source id for its identity, so the same content sent twice is stored
once.

## Credits and errors

Every Ingest and every Recall spends credits on your past.dev plan. The
connection check (`PastDevClient().check_connection()`, which reads the
project's audiences) and Delete data point are free.

An error from the API raises `PastDevError` with the API's `code` (for
example `out-of-credits`), the HTTP `status`, the message and the
`request_id`. Give the request id to past.dev support when you ask about a
call. The retriever raises it. The tools return it to the model as text, and
tell it not to retry when a retry cannot help. The middleware logs it and
lets the agent run on.

The client sends a request again only when the API answers 429 for the rate
limit, after the wait the API asks for (two times at most). It never retries
`402 out-of-credits`, a monthly cap, or a `400`.

## The HTTP client

`PastDevClient` is a small client for the calls this package uses. You can
use it on its own:

```python
from langchain_pastdotdev import PastDevClient

with PastDevClient() as past:
    past.check_connection()
    past.ingest("The customer moved to Lyon.", identity="user-42", id="crm-note-17")
    page = past.recall("Where does the customer live?", identity="user-42", limit=5)
    past.delete_data_point("crm-note-17")
```

## Development

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"
pytest
```

The tests run a real `create_agent` graph with a scripted chat model and use
`httpx.MockTransport` for past.dev, so they need no key and no network. One
live test runs a real Ingest, Recall and Delete data point when
`PAST_API_KEY` is set. It spends a few credits.

## License

MIT

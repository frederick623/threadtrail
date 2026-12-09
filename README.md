# ThreadTrail

ThreadTrail is a local Python library for turning work updates into evidence-backed timelines. Give it a database and a model, feed it text, and read the same event in every relevant outcome, project, system, or person view. The core uses Python 3.11+ and SQLite with FTS5 and has no third-party runtime dependency.

## Install

```sh
python -m pip install /path/to/threadtrail                      # core only
python -m pip install '/path/to/threadtrail[embeddings,llm]'    # plus local model runners
```

Use `pip install -e` when developing both projects together. To distribute it internally, build a wheel with `python -m pip wheel --no-deps .` and declare `threadtrail==0.1.0` as a dependency.

## Quick start

```python
import asyncio
from threadtrail import Tracker


async def main():
    with Tracker("work.sqlite", llm="/models/instruct.gguf") as tracker:
        await tracker.ingest("Maya: the Acme SSO rollout is blocked pending a certificate.",
                             source="teams", link="https://teams.example/messages/42")
        await tracker.ingest("Acme received the certificate. SSO is unblocked.", source="jira")

        for topic in tracker.topics():
            print(tracker.view(topic.id).render_markdown())   # state, blockers, next action, cited timeline
        print(tracker.entity_view("Maya", role="reported_by").render_markdown())


asyncio.run(main())
```

That is the whole write path: one import, one constructor, one method. There are no entities to register and no pipeline to assemble first.

## Choosing models

`Tracker(db, llm=..., embedder=...)` takes whatever you already have.

| Argument | Accepts |
|---|---|
| `db` | A SQLite path, an open `sqlite3.Connection`, or nothing for an in-memory database |
| `llm` | A function, a client object, or the path of a local GGUF file (needs the `llm` extra) |
| `embedder` | Optional. A function, a client object, or the path of a local Sentence Transformers directory (needs the `embeddings` extra) |

A function is the quickest way to connect a hosted or in-house model:

```python
def my_llm(messages):          # chat-style [{"role": ..., "content": ...}] in, JSON text out; may be async
    reply = client.chat.completions.create(model="...", messages=messages)
    return reply.choices[0].message.content

def my_embedder(texts):        # list of strings in, one vector per string out
    return model.encode(texts)

tracker = Tracker("work.sqlite", llm=my_llm, embedder=my_embedder)
```

The prompt tells the model which JSON to return, and a reply wrapped in prose or a code fence is still parsed. A client object needs `complete_json(task, messages, json_schema)` for an LLM or `embed(texts)` for an embedder.

- The **LLM** extracts claims from the text and compares them with known facts.
- The **embedder** only proposes candidates that share no wording; similarity alone never merges anything. Without one, retrieval uses identifiers, entity links, and full-text search.
- No weights are bundled or fetched. After changing embedding models, `await tracker.rebuild_embeddings()` refreshes the index without touching facts.

## Ingesting

`await tracker.ingest(text, ...)` takes the text plus optional keyword details:

| Keyword | Meaning |
|---|---|
| `source`, `link` | Where the update came from; shown in citations |
| `timestamp` | When it was reported. Defaults to now, so pass it when importing history: an old update must not look like progress made today |
| `item_id`, `revision` | Identify an item that can be edited. A higher revision supersedes the evidence of the earlier one |
| `thread_id`, `author` | Source context. These are hints, not proof of a topic or of a person's role |

Ingesting is replay-safe. Without an `item_id` the text identifies itself, so the same text from the same source is processed once. `ingest` returns an `IngestResult` with a `status` of `processed`, `skipped`, or `stale`, the event each claim created or joined, and anything rejected. `await tracker.ingest_many(texts)` handles a batch.

`ingest` is async, so `await` it directly in an async host. Keep one tracker per writer. With a caller-owned connection, ThreadTrail uses `tt_` tables and savepoints and leaves the connection and its transaction to the caller.

## Reading

Every lookup accepts an ID, a name, or an alias, and returns objects with `render_markdown()`.

- **Outcomes:** `tracker.topics()` lists them. `tracker.view(topic)` returns one outcome's current state, last change, blockers, next action, conflicts, and timeline. `await tracker.label_topic(topic_id, "q3")` tags an outcome, and `tracker.topics(labels=["q3"])` filters by tag.
- **Projects, systems, people:** `tracker.entity_view(entity, role=...)` returns a deduplicated timeline plus progress `groups` per outcome. Each assertion's `reasons` say why it was selected. Roles are plain strings: `reported_by`, `assigned_to`, and `owns_project` for a person, `concerns_project` and `tracks_outcome` for a project, `affects_system` for a system. Reporting a blocker is not owning the project, so the views differ.
- **Search:** `tracker.search("certificate")` returns matching events.
- **Saved views:** `await tracker.save_view("maya-reports", "Maya", role="reported_by")` stores the filter; `tracker.saved_view("maya-reports")` reruns it on current facts.

Names met while ingesting are registered as they appear: the first mention of "Maya" creates the person `maya`. A name matching several entities is never guessed; it waits in `tracker.reviews()`. To fix IDs, aliases, or external identifiers up front, call `await tracker.register_entity("sso", "system", "Single sign-on", aliases=["SSO"])`. Set `TrackerConfig(auto_register_entities=False)` to send unknown names to review instead.

## Review and corrections

`tracker.reviews()` lists open topic, entity, and uncertain-event matches; resolve them with `resolve_review`, `resolve_entity_review`, or `resolve_event_review`. An uncertain event stays separate until reviewed. `split_claim`, `merge_events`, `merge_topics`, `reassign_claim`, `correct_role`, and `resolve_conflict` correct mistakes using the IDs shown in a view. Decisions survive reopening the database.

## Structured input without a model

A connector that already knows the facts can skip the LLM by passing `claims`. Nothing else is needed, so `Tracker("work.sqlite")` works with no model at all.

```python
from threadtrail import ClaimDraft, Tracker

text = "The Acme rollout is blocked pending a certificate."
await tracker.ingest(text, source="teams", claims=[ClaimDraft(
    subject="Enable SSO for Acme", assertion="Waiting for certificate", quote=text, kind="blocker",
    event_key="acme-sso:missing-cert", relationships=[("affects_system", "sso"), ("reported_by", "Maya")],
)])
```

- `quote` must come from the text; whitespace and typographic quote differences are tolerated, and the verbatim span is stored. Unsupported claims are returned in `IngestResult.rejected`. `claims=[]` records chatter.
- `event_key` is a stable name for **one fact**, not a ticket. Use the same key for paraphrases and `resolves=("acme-sso:missing-cert",)` or `conflicts_with=(...)` to refer to another fact, even one that arrives later. Without keys, identical subject and assertion identify a duplicate. `detail` adds separately cited information; `effective_at` is when it happened, as distinct from when it was reported.
- Relationships are `(role, target)` pairs; `owns_project` and `tracks_outcome` take `(role, target, subject)`, for example `("owns_project", "acme", "maya")`. Add them only when the quote supports them. `Relationship(...)` adds `valid_from` (inclusive) and `valid_to` (exclusive).
- `SourceRecord` or an equivalent mapping can replace the text when a connector already produces normalized records with `ticket_refs`, `labels`, or `quoted_records`.

To replace one pipeline stage, pass `extractor=`, `topic_judge=`, or `event_judge=`; the protocols are in `threadtrail.ports`, the LLM-backed defaults in `threadtrail.llm`, and enums such as `ClaimKind` and `Role` in `threadtrail.models`.

## Plan and evaluation

[plans.md](plans.md) defines the milestones and acceptance scenario. `python -m unittest discover` exercises late forwards, retries, edits, group and role selection, corrections, and an offline installation into a separate consumer environment.

Run the labeled fixture with `python -m threadtrail.benchmark` for the no-model baseline. To measure your models, run:

```sh
python -m threadtrail.benchmark --top-k 1 \
    --embedding-model /models/sentence-transformer --llm-model /models/instruct.gguf
```

The report separates FTS hits from embedding-only hits and counts false event merges and missed duplicates. It uses labeled extraction and outcome routing to isolate retrieval and event comparison. Without `--llm-model`, comparison uses the fixture oracle; its scores are **not** LLM quality measurements.

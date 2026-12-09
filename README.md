# ThreadTrail

ThreadTrail is a local Python library for turning work updates into evidence-backed timelines. Store an event once and see it in every relevant outcome, project, system, or person view. The core uses Python 3.11+ and SQLite with FTS5. It needs no model, service, API key, or third-party runtime dependency.

## Use it in another project

In the consuming project's virtual environment, install the checkout:

```sh
python -m pip install /path/to/threadtrail
```

Use `python -m pip install -e /path/to/threadtrail` when developing both projects together. To distribute it internally, build a wheel with `python -m pip wheel --no-deps .` in this repository and make it available on your package index or via `--find-links`. A consumer can then declare `dependencies = ["threadtrail==0.1.0"]` in its `pyproject.toml`. No copying modules or modifying `sys.path` is necessary.

```python
import asyncio
from threadtrail import ClaimDraft, ClaimKind, Entity, EntityKind, Relationship, Role, SourceRecord, Tracker


async def main():
    with Tracker("work.sqlite") as tracker:  # Tracker() uses an in-memory database
        await tracker.register_entity(Entity("sso", EntityKind.SYSTEM, "Single sign-on"))
        record = SourceRecord.from_mapping({
            "source": "Teams", "item_id": "42", "revision": "1", "timestamp": "2025-03-01T10:00:00Z",
            "text": "The Acme rollout is blocked pending a certificate.",
            "link": "https://teams.example/messages/42",
        })
        await tracker.ingest(record, claims=[ClaimDraft(
            subject="Enable SSO for Acme", assertion="Waiting for certificate",
            quote=record.text, kind=ClaimKind.BLOCKER, event_key="acme-sso:missing-cert",
            relationships=(Relationship(Role.AFFECTS_SYSTEM, "sso"),),
        )])
        report = tracker.entity_view("sso")
        print(report.timeline[0].text, report.timeline[0].evidence[0].link)
        print(tracker.search("certificate")[0].id)  # same event as report.timeline[0].event_id


if __name__ == "__main__":
    asyncio.run(main())
```

In an async host, `await tracker.ingest(...)` directly. Keep one tracker per writer. `Tracker` also accepts a `Path`, `TrackerStore`, or `sqlite3.Connection`. A caller-owned connection stays open, keeps its row factory, and retains control of its transaction; ThreadTrail uses `tt_` tables and savepoints.

## Ingestion and views

- **Records and claims:** `SourceRecord` calls the report timestamp `recorded_at`; `from_mapping` also accepts `timestamp`. Supply the source URL for clickable citations. An optional author or quoted-record reference is source context, not proof of a person's role. Pass `claims=[]` for chatter. A draft's `quote` must be a verbatim substring; invalid quotes are returned in `IngestResult.rejected`. A claim's optional `effective_at` is distinct from the report time.
- **Event identity:** Structured inputs can give paraphrases the same canonical subject and assertion, or use a stable, globally scoped `event_key` for **one fact**, not a whole ticket. `detail` adds separately cited information. Use distinct keys for distinct milestones; `resolves=("acme-sso:missing-cert",)` or `conflicts_with=(...)` refers to other fact keys, even when the target arrives later. A forward adds provenance, not independent confirmation. Replaying a revision is a no-op; an edit withdraws only the evidence it supersedes.
- **Entity views:** Register stable entity IDs, optionally with `aliases` and `external_ids`. Add `CONCERNS_OUTCOME`, `CONCERNS_PROJECT`, `AFFECTS_SYSTEM`, `REPORTED_BY`, or `ASSIGNED_TO` relationships to a claim. Use `Relationship(Role.TRACKS_OUTCOME, outcome_id, subject=project_id)` and `Relationship(Role.OWNS_PROJECT, project_id, subject=person_id)` only when the quote supports those facts. `valid_from` is inclusive and `valid_to` exclusive. Ambiguous names go to review, not the closest match.
- **Progress:** `tracker.view(outcome_id)` returns one outcome's current state, last change, blockers, next action, conflicts, and timeline. `tracker.entity_view(entity_id, role=...)` returns a deduplicated timeline plus progress `groups` keyed by outcome ID. Each assertion's `reasons` explains the selection with evidence. `await tracker.save_view("maya-reports", maya_id, role=Role.REPORTED_BY)` persists just the filter; `tracker.saved_view("maya-reports")` reruns it against current facts.
- **Review:** `tracker.reviews()` lists open topic, entity, and uncertain-event matches. Use `resolve_review`, `resolve_entity_review`, or `resolve_event_review` for the corresponding stage. An uncertain event stays separate until reviewed. `split_claim`, `merge_events`, `correct_role`, and `resolve_conflict` are async corrections; use the claim, event, relationship, or conflict ID returned in the view. Review decisions and corrections survive reopening the database.

## Optional local models

The default path uses exact identifiers, entity links, and SQLite full-text search. Retrieval proposes candidates across outcomes; similarity alone does not merge them. For semantic candidates, install the `embeddings` extra and supply a **local model directory**. For prose extraction and comparison, install the `llm` extra and supply an instruction-tuned **local GGUF file**.

```sh
python -m pip install '/path/to/threadtrail[embeddings,llm]'
```

```python
from threadtrail import LlamaCppLLM, SentenceTransformerEmbedder, Tracker

with Tracker.with_llm(
    "work.sqlite", LlamaCppLLM("/models/instruct.gguf"),
    embedder=SentenceTransformerEmbedder("/models/sentence-transformer"),
) as tracker:
    ...  # in your async pipeline: await tracker.ingest(record)
```

No weights are bundled or fetched on import. The two adapters are independent; structured claims work with just an embedder, and prose works without embeddings. Existing hosts can inject their own `JsonLLM`, `Embedder`, `ClaimExtractor`, `TopicJudge`, or `EventJudge`. `HashingEmbedder` remains available as a lexical alternative, not a pretrained model. After changing embedding models, `await tracker.rebuild_embeddings()` refreshes the derived index without changing facts or review decisions.

## Plan and evaluation

[plans.md](plans.md) defines the milestones and acceptance scenario. `python -m unittest discover` exercises late forwards, retries, edits, group and role selection, corrections, and an offline installation into a separate consumer environment.

Run the labeled fixture with `python -m threadtrail.benchmark` for the no-model baseline. To measure your models, run:

```sh
python -m threadtrail.benchmark --top-k 1 \
    --embedding-model /models/sentence-transformer --llm-model /models/instruct.gguf
```

The report separates FTS hits from embedding-only hits and counts false event merges and missed duplicates. It uses labeled extraction and outcome routing to isolate retrieval and event comparison. Without `--llm-model`, comparison uses the fixture oracle; its scores are **not** LLM quality measurements.

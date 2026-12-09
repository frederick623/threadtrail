"""Replay-safe ingestion, outcome routing, cross-source reconciliation and reviewer corrections."""

from __future__ import annotations

import asyncio
import inspect
import sqlite3
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from .adapters import as_embedder, as_llm, embedder_identity
from .llm import LLMClaimExtractor, LLMEventJudge, LLMTopicJudge
from .matching import ExactEventJudge, ExactTopicJudge, different_context, different_occurrences
from .models import (
    Attribution,
    Claim,
    ClaimDraft,
    ClaimOutcome,
    Entity,
    EntityKind,
    Event,
    EventAction,
    EventDecision,
    EvidenceRole,
    IngestResult,
    ReviewItem,
    Role,
    SourceRecord,
    Topic,
    TopicAction,
    TopicCandidate,
    TopicDecision,
    revision_rank,
    to_utc_iso,
)
from .ports import ClaimExtractor, Embedder, EventJudge, JsonLLM, TopicJudge
from .store import TrackerStore
from .text import (
    DEFAULT_TICKET_PATTERN,
    contains_phrase,
    detect_attribution,
    find_ticket_refs,
    locate_quote,
    nearest,
    normalize_for_match,
)
from .view import ProgressView, ThreadView, build_thread_view, build_view, validate_view_role


@dataclass(frozen=True)
class TrackerConfig:
    max_topic_candidates: int = 8
    max_event_candidates: int = 12
    # Similarity scales differ by model (unrelated text scores ~0.5 with BGE, ~0 with hashing), so the embedder
    # proposes its `semantic_top_k` nearest topics/events; `semantic_min_similarity` is only a floor.
    semantic_top_k: int = 5
    semantic_min_similarity: float = 0.25
    recent_events_per_candidate: int = 3
    ticket_pattern: str = DEFAULT_TICKET_PATTERN
    learn_ticket_refs: bool = True
    # A person, system or project named for the first time becomes an entity; ambiguous names still go to review.
    auto_register_entities: bool = True


class Tracker:
    """Turns work updates into outcome-centred topics with evidence-backed events.

    `Tracker(db, llm=..., embedder=...)` then `await tracker.ingest(text)` is the whole write path.

    - `db`: a SQLite path, an open `sqlite3.Connection`, or nothing for an in-memory database.
    - `llm`: reads prose and compares facts. A client with `complete_json`, a `fn(messages) -> str` (sync or
      async, chat-style role/content dicts in, JSON text out), or the path of a local GGUF file.
    - `embedder`: optional semantic retrieval. A client with `embed`, a `fn(texts) -> vectors`, or the path of a
      local Sentence Transformers directory.

    `extractor`, `topic_judge` and `event_judge` replace single pipeline stages and are rarely needed.
    """

    def __init__(
        self,
        db: TrackerStore | str | Path | sqlite3.Connection | None = None,
        *,
        llm: JsonLLM | Callable[[list[dict[str, str]]], Any] | str | Path | None = None,
        embedder: Embedder | Callable[[list[str]], Any] | str | Path | None = None,
        config: TrackerConfig | None = None,
        extractor: ClaimExtractor | None = None,
        topic_judge: TopicJudge | None = None,
        event_judge: EventJudge | None = None,
    ) -> None:
        client = as_llm(llm)
        self.embedder = as_embedder(embedder)
        self.extractor = extractor or (LLMClaimExtractor(client) if client else None)
        self.topic_judge = topic_judge or (LLMTopicJudge(client) if client else ExactTopicJudge())
        self.event_judge = event_judge or (LLMEventJudge(client) if client else ExactEventJudge())
        self.config = config or TrackerConfig()
        self._lock = asyncio.Lock()
        # Open the database last so a model that fails to load does not leak a connection.
        self._owns_store = not isinstance(db, TrackerStore)
        self.store = db if isinstance(db, TrackerStore) else TrackerStore(db if db is not None else ":memory:")

    def __enter__(self) -> Tracker:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_store:
            self.store.close()

    # ================================================================== ingestion
    async def ingest(
        self,
        content: str | SourceRecord | Mapping[str, Any],
        *,
        source: str | None = None,
        item_id: str | None = None,
        revision: str | int | None = None,
        timestamp: str | datetime | None = None,
        link: str | None = None,
        thread_id: str | None = None,
        author: str | None = None,
        claims: Iterable[ClaimDraft] | None = None,
    ) -> IngestResult:
        """Ingest one update atomically; replaying it is a no-op.

        `content` is normally the text itself. The keyword details are optional: `source` and `link` make
        citations useful, `timestamp` says when it was reported (default: now), and `item_id` with a higher
        `revision` marks an edit of something ingested before. Without an `item_id` the text identifies itself.
        A `SourceRecord` or an equivalent mapping is accepted in place of text. `claims` supplies structured
        claims instead of asking the LLM; `claims=[]` records chatter.
        """
        details = {k: v for k, v in (("source", source), ("item_id", item_id), ("revision", revision),
                                     ("timestamp", timestamp), ("link", link), ("thread_id", thread_id),
                                     ("author", author)) if v is not None}
        if isinstance(content, str):
            record = SourceRecord.from_text(content, **details)
        elif details:
            raise TypeError(f"{', '.join(details)} can only accompany plain text; set them on the record instead.")
        else:
            record = content if isinstance(content, SourceRecord) else SourceRecord.from_mapping(content)

        async with self._lock:
            if self.store.has_revision(*record.key):
                return IngestResult(record.key, "skipped")

            latest = self.store.max_revision_rank(record.source, record.item_id)
            rank = revision_rank(record.revision)
            if latest is not None and latest > rank:
                # An older revision arriving late: keep it as history only.
                with self.store.transaction():
                    self.store.insert_record(record, state="superseded", extracted=False)
                return IngestResult(record.key, "stale")

            if claims is not None:
                drafts = list(claims)
            elif self.extractor is not None:
                drafts = await self.extractor.extract(record)
            else:
                raise ValueError("Reading prose needs a model: create the Tracker with llm=..., or pass claims=[...].")
            with self.store.transaction():
                # Another tracker may have finished this item while extraction awaited a model.
                if self.store.has_revision(*record.key):
                    return IngestResult(record.key, "skipped")
                latest = self.store.max_revision_rank(record.source, record.item_id)
                if latest is not None and latest > rank:
                    self.store.insert_record(record, state="superseded", extracted=False)
                    return IngestResult(record.key, "stale")
                await self._sync_embedding_index()
                return await self._ingest_locked(record, rank, drafts)

    async def ingest_many(self, records: Iterable[str | SourceRecord | Mapping[str, Any]]) -> list[IngestResult]:
        return [await self.ingest(r) for r in records]

    async def _ingest_locked(self, record: SourceRecord, rank: str, drafts: list[ClaimDraft]) -> IngestResult:
        result = IngestResult(record.key, "processed")
        record_id = self.store.insert_record(record, state="current", extracted=True)

        superseded, affected = self.store.supersede_older_revisions(record.source, record.item_id, rank)
        result.superseded_claims = superseded
        for event_id in affected:
            self.store.recompute_event(event_id)

        valid: list[ClaimDraft] = []
        for draft in drafts:
            prepared, reason = self._prepare_draft(record, draft)
            if prepared is None:
                result.rejected.append((draft, reason))
            else:
                valid.append(prepared)
        if not valid:
            return result

        vectors = await self._vectors([f"{d.subject} {d.assertion} {d.scope or ''}" for d in valid])
        for i, (draft, vec) in enumerate(zip(valid, vectors, strict=True)):
            claim = self.store.insert_claim(record_id, record, i, draft, vec)
            self.store.add_relationships(claim, draft.relationships,
                                         create_missing=self.config.auto_register_entities)
            outcome = await self._route(claim)
            if outcome.topic_id and outcome.review_id is None:
                claim = self.store.get_claim(claim.id) or claim
                event_id, action = await self._reconcile(claim, outcome.topic_id)
                outcome.event_id, outcome.event_action = event_id, action
                outcome.review_id = self.store.open_review_id(claim.id)
            result.claims.append(outcome)
        return result

    async def _vectors(self, texts: list[str]) -> list[list[float] | None]:
        if self.embedder is None or not texts:
            return [None] * len(texts)
        embed = self.embedder.embed
        if inspect.iscoroutinefunction(embed):
            vectors = await embed(texts)
        else:
            # Local inference is CPU-bound: run it off the event loop so the host stays responsive.
            vectors = await asyncio.to_thread(embed, texts)
            if inspect.isawaitable(vectors):
                vectors = await vectors
        return list(vectors)

    def _nearest(self, rows: Iterable[tuple[str, bytes]], query: list[float] | None) -> list[tuple[str, float]]:
        """The `semantic_top_k` closest keys (best vector per key) at or above the similarity floor."""
        return nearest(rows, query, self.config.semantic_top_k, self.config.semantic_min_similarity)

    async def _sync_embedding_index(self) -> None:
        """Vectors from different models are not comparable: re-embed stored text when the embedder changed."""
        current = embedder_identity(self.embedder)
        if self.store.get_meta("embedding_model") != current:
            if self.embedder is not None:
                await self._reembed_all()
            self.store.set_meta("embedding_model", current)

    def _prepare_draft(self, record: SourceRecord, draft: ClaimDraft) -> tuple[ClaimDraft | None, str]:
        quote = locate_quote(draft.quote, record.text)
        if quote is None:
            return None, "supporting quote not found in record text"
        attribution = detect_attribution(quote, record.text) or Attribution.ORIGINAL
        if draft.attribution != Attribution.ORIGINAL and attribution == Attribution.ORIGINAL:
            attribution = draft.attribution  # trust the extractor when it saw quoting we could not detect
        refs = dict.fromkeys(
            [
                *(r.upper() for r in draft.ticket_refs),
                *find_ticket_refs(f"{draft.subject} {draft.assertion} {draft.quote}", self.config.ticket_pattern),
                *(r.upper() for r in record.ticket_refs),
            ]
        )
        labels = dict.fromkeys([*record.labels, *draft.labels])
        return replace(draft, quote=quote, attribution=attribution, ticket_refs=tuple(refs), labels=tuple(labels),
                       effective_at=to_utc_iso(draft.effective_at)), ""

    # ================================================================== topic routing
    def topic_candidates(self, claim: Claim) -> list[TopicCandidate]:
        topics = {t.id: t for t in self.store.list_topics()}
        signals: dict[str, set[str]] = {}
        scores: dict[str, float] = {}

        def add(topic_id: str, signal: str, score: float) -> None:
            if topic_id in topics:
                signals.setdefault(topic_id, set()).add(signal)
                scores[topic_id] = max(scores.get(topic_id, 0.0), score)

        refs = set(claim.ticket_refs)
        text = normalize_for_match(claim.text)
        at = claim.effective_at or claim.recorded_at
        projects = {r.target_id for r in self.store.relationships(claim.id)
                    if r.role == Role.CONCERNS_PROJECT and r.applies_at(at)}
        by_project = self.store.projects_by_topic(at) if projects else {}
        for t in topics.values():
            if projects.intersection(by_project.get(t.id, ())):
                add(t.id, "project", 1.0)
            if refs & set(t.ticket_refs):
                add(t.id, "ticket", 2.0)
            if any(contains_phrase(text, alias) for alias in (t.title, *t.aliases)):
                add(t.id, "alias", 2.0)
        if claim.thread_id:
            for tid in self.store.topic_ids_for_thread(claim.thread_id, exclude_claim=claim.id):
                add(tid, "thread", 1.0)
        for tid in self.store.topic_ids_for_item(claim.source, claim.item_id):
            add(tid, "thread", 1.0)

        for e in self.search(claim.text, limit=self.config.max_topic_candidates):
            for ev in e.support:
                if ev.topic_id:
                    add(ev.topic_id, "fts", 1.0)
        if self.embedder is not None:
            for tid, sim in self._nearest(self.store.topic_vectors(), claim.embedding):
                add(tid, "semantic", sim)
            for tid, sim in self._nearest(self.store.routed_claim_vectors(), claim.embedding):
                add(self.store.resolve_topic_id(tid), "event_semantic", sim)

        for tid, why in signals.items():
            if by_project.get(tid) and projects.isdisjoint(by_project[tid]):
                why.add("different_project")
        ranked = sorted(signals, key=lambda tid: ("different_project" in signals[tid],
                                                  -(scores[tid] + 0.1 * len(signals[tid])), topics[tid].created_at, tid))
        out: list[TopicCandidate] = []
        for tid in ranked[: self.config.max_topic_candidates]:
            recent = self.store.events_for_topic(tid)[-self.config.recent_events_per_candidate :]
            out.append(TopicCandidate(topics[tid], tuple(sorted(signals[tid])), scores[tid], [e.assertion for e in recent]))
        return out

    async def _route(self, claim: Claim) -> ClaimOutcome:
        for edge in self.store.relationships(claim.id):
            if edge.role == Role.CONCERNS_OUTCOME and edge.applies_at(claim.effective_at or claim.recorded_at):
                self._learn_refs(edge.target_id, claim)
                self.store.set_claim_topic(claim.id, edge.target_id, "routed")
                return ClaimOutcome(claim.id, edge.target_id, None, TopicAction.EXISTING, None)
        pending = self.store.pending_outcome(claim.id)
        if pending:
            self.store.set_claim_topic(claim.id, None, "review")
            return ClaimOutcome(claim.id, None, None, TopicAction.AMBIGUOUS, None, pending)
        candidates = self.topic_candidates(claim)
        decision = await self.topic_judge.decide(claim, candidates)
        valid = {c.topic.id for c in candidates}
        if decision.action == TopicAction.EXISTING and decision.topic_id not in valid:
            decision = TopicDecision(
                TopicAction.AMBIGUOUS, reason=f"judge chose a non-candidate topic ({decision.reason})",
                candidate_ids=tuple(valid),
            )

        if decision.action == TopicAction.AMBIGUOUS:
            cands = [c for c in decision.candidate_ids if c in valid] or sorted(valid)
            review_id = self.store.add_review(claim.id, "topic", cands, decision.reason or "ambiguous topic")
            self.store.set_claim_topic(claim.id, None, "review")
            return ClaimOutcome(claim.id, None, None, decision.action, None, review_id)

        if decision.action == TopicAction.NEW:
            topic_id = await self._create_topic(claim, decision.title, decision.scope, decision.aliases)
        else:
            topic_id = decision.topic_id or ""
            self._learn_refs(topic_id, claim)
        self.store.set_claim_topic(claim.id, topic_id, "routed")
        return ClaimOutcome(claim.id, topic_id, None, decision.action, None)

    async def _create_topic(self, claim: Claim, title: str | None, scope: str | None, aliases: Iterable[str]) -> str:
        title = title or claim.subject
        scope = scope if scope is not None else claim.scope
        alias_set = {a for a in aliases if a and a.lower() != title.lower()}
        vec = (await self._vectors([" ".join([title, scope or "", *sorted(alias_set)])]))[0]
        return self.store.insert_topic(title, scope, alias_set, claim.ticket_refs, vec)

    def _learn_refs(self, topic_id: str, claim: Claim) -> None:
        if not self.config.learn_ticket_refs or claim.attribution != Attribution.ORIGINAL or not claim.ticket_refs:
            return
        topic = self.store.get_topic(topic_id)
        if topic and not set(claim.ticket_refs) <= set(topic.ticket_refs):
            self.store.update_topic(topic.id, ticket_refs=[*topic.ticket_refs, *claim.ticket_refs])

    # ================================================================== event reconciliation
    def event_candidates(self, claim: Claim, topic_id: str) -> list[Event]:
        limit = self.config.max_event_candidates
        scores = self.store.candidate_scores(claim, topic_id, limit)
        if self.embedder is not None:
            for eid, sim in self._nearest(self.store.event_claim_vectors(), claim.embedding):
                scores[eid] = scores.get(eid, 0) + 1 + sim
        return self.store.events_by_ids(sorted(scores, key=lambda eid: (-scores[eid], eid))[:limit])

    async def _reconcile(self, claim: Claim, topic_id: str) -> tuple[str, EventAction]:
        topic = self.store.get_topic(topic_id)
        assert topic is not None
        counterparts = self.store.declared_counterparts(claim.id)
        candidates = [e for e in self.event_candidates(claim, topic.id) if e.id not in counterparts]
        if candidates:
            decision = await self.event_judge.decide(claim, topic, candidates)
        else:
            decision = EventDecision(EventAction.NEW, reason="no candidate events")
        by_id = {e.id: e for e in candidates}
        valid = by_id.keys()
        if decision.action not in (EventAction.NEW, EventAction.UNCERTAIN) and decision.event_id not in valid:
            # Never merge into something we did not show the judge; a visible duplicate beats a lost milestone.
            decision = replace(decision, action=EventAction.NEW, event_id=None)

        if decision.action in (EventAction.DUPLICATE, EventAction.ENRICHMENT):
            target_event = by_id[decision.event_id or ""]
            if different_occurrences(claim, target_event):
                decision = EventDecision(EventAction.NEW, reason="Incompatible scope, time, modality or fact key")
            elif claim.event_key not in target_event.event_keys and self._ambiguous_identity(claim, target_event):
                decision = EventDecision(EventAction.UNCERTAIN, target_event.id,
                                         "No shared fact key and the supplied project or outcome context differs")
        elif decision.action == EventAction.CONFLICT and different_context(claim, by_id[decision.event_id or ""]):
            decision = EventDecision(EventAction.NEW, reason="Different scope, time or modality explains the reports")

        if decision.action == EventAction.DUPLICATE:
            event_id = decision.event_id or ""
            self.store.add_evidence(event_id, claim.id, EvidenceRole.DUPLICATE, claim.detail)
        elif decision.action == EventAction.ENRICHMENT:
            event_id = decision.event_id or ""
            detail = decision.detail or claim.detail or claim.assertion
            self.store.add_evidence(event_id, claim.id, EvidenceRole.ENRICHMENT, detail)
        else:
            event_id = self.store.insert_event(topic.id, claim)
            self.store.add_evidence(event_id, claim.id, EvidenceRole.ORIGIN, claim.detail)
            if decision.action == EventAction.CONFLICT and decision.event_id:
                self._link_decision(claim, event_id, decision.event_id, "conflicts_with")
            elif decision.action == EventAction.UNCERTAIN:
                uncertain = [i for i in (*decision.candidate_ids, decision.event_id) if i in valid]
                self.store.add_review(claim.id, "event", uncertain or sorted(valid),
                                      decision.reason or "Uncertain event match")
        self.store.recompute_event(event_id)

        for target in decision.resolves:
            if target in valid:
                self._link_decision(claim, event_id, target, "resolves")
        for source in decision.resolved_by:
            if source in valid:
                self._link_decision(claim, event_id, source, "resolves", reverse=True)
        self.store.link_references(claim.id)
        self.store.relink_claim(claim.id)
        if counterparts and decision.action == EventAction.NEW and any(
            link.relation == "conflicts_with" for link in self.store.links_for_events([event_id])
        ):
            return event_id, EventAction.CONFLICT
        return event_id, decision.action

    def _ambiguous_identity(self, claim: Claim, event: Event) -> bool:
        def context(ids: Iterable[str], at: str) -> set[tuple[Role, str]]:
            return {(r.role, r.target_id) for cid in ids for r in self.store.relationships(cid)
                    if r.role in (Role.CONCERNS_PROJECT, Role.CONCERNS_OUTCOME) and r.applies_at(at)}

        incoming = context([claim.id], claim.effective_at or claim.recorded_at)
        existing = context((ev.claim_id for ev in event.evidence if not ev.superseded), event.sort_at)
        if (incoming or existing) and incoming.isdisjoint(existing):
            return True
        for role in (Role.CONCERNS_PROJECT, Role.CONCERNS_OUTCOME):
            a, b = ({id_ for r, id_ in group if r == role} for group in (incoming, existing))
            if a and b and a.isdisjoint(b):
                return True
        return False

    def _link_decision(self, claim: Claim, event_id: str, other_id: str, relation: str, reverse: bool = False) -> None:
        for ev in self._require_event(other_id).support:
            if reverse:
                self.store.add_link(other_id, event_id, relation, support=(ev.claim_id, claim.id))
            else:
                self.store.add_link(event_id, other_id, relation, support=(claim.id, ev.claim_id))

    # ================================================================== read API
    def view(self, topic_id: str) -> ProgressView:
        """Progress of one outcome, named by topic ID, title or alias."""
        return build_view(self.store, topic_id)

    def search(self, text: str, *, limit: int = 20) -> list[Event]:
        """Full-text search of live evidence, ranked and deduplicated by event."""
        return self.store.events_by_ids(self.store.search_ids(text, limit))

    async def register_entity(self, entity: Entity | str, kind: EntityKind | str | None = None,
                              name: str | None = None, *, aliases: Iterable[str] = (),
                              external_ids: Iterable[str] = ()) -> None:
        """Declare an outcome, project, system or person up front, e.g. `register_entity("sso", "system",
        "Single sign-on", aliases=["SSO"])`. Optional: unknown names met during ingestion are registered as found."""
        if not isinstance(entity, Entity):
            if kind is None:
                raise TypeError("register_entity needs a kind: outcome, project, system or person")
            entity = Entity(entity, EntityKind(kind), name or entity, tuple(aliases), tuple(external_ids))
        async with self._lock:
            with self.store.transaction():
                await self._sync_embedding_index()
                self.store.put_entity(entity)
                if entity.kind == EntityKind.OUTCOME:
                    vec = (await self._vectors([" ".join([entity.name, *entity.aliases])]))[0]
                    if self.store.get_topic(entity.id):
                        self.store.update_topic(entity.id, title=entity.name, aliases=entity.aliases, embedding=vec)
                    else:
                        self.store.insert_topic(entity.name, None, entity.aliases, (), vec, topic_id=entity.id)

    def entity_view(self, entity_id: str, *, role: Role | str | None = None) -> ThreadView:
        """Everything touching an entity, named by ID, name or alias; `role` narrows why (e.g. "reported_by")."""
        return build_thread_view(self.store, entity_id, role)

    async def save_view(self, name: str, entity_id: str, *, role: Role | str | None = None) -> None:
        role = Role(role) if role else None
        async with self._lock:
            with self.store.transaction():
                entity = self.store.find_entity(entity_id)
                if not entity:
                    raise KeyError(entity_id)
                validate_view_role(entity.kind, role)
                self.store.save_view(name, entity.id, role)

    def saved_view(self, name: str) -> ThreadView:
        entity_id, role = self.store.view_rule(name)
        return self.entity_view(entity_id, role=role)

    async def rebuild_embeddings(self) -> None:
        """Re-index immutable text with the configured embedder without reprocessing any facts.

        Rarely needed: the next write re-embeds automatically when the embedder's identity changes."""
        async with self._lock:
            with self.store.transaction():
                await self._reembed_all()
                self.store.set_meta("embedding_model", embedder_identity(self.embedder))

    async def _reembed_all(self) -> None:
        claims = self.store.claims(active_only=False)
        topics = self.store.list_topics()
        texts = [f"{c.subject} {c.assertion} {c.scope or ''}" for c in claims]
        texts += [" ".join([t.title, t.scope or "", *t.aliases]) for t in topics]
        kinds = [("claim", c.id) for c in claims] + [("topic", t.id) for t in topics]
        for (kind, row_id), vec in zip(kinds, await self._vectors(texts), strict=True):
            self.store.set_embedding(kind, row_id, vec)

    def topics(self, labels: Iterable[str] = (), match: Literal["any", "all"] = "any") -> list[Topic]:
        wanted = set(labels)
        topics = self.store.list_topics()
        if not wanted:
            return topics
        test = (lambda t: wanted & set(t.labels)) if match == "any" else (lambda t: wanted <= set(t.labels))
        return [t for t in topics if test(t)]

    def views(self, labels: Iterable[str] = (), match: Literal["any", "all"] = "any") -> list[ProgressView]:
        return [self.view(t.id) for t in self.topics(labels, match)]

    def group_by_label(self, prefix: str = "") -> dict[str, list[Topic]]:
        """Multi-label grouping: a topic appears under every label it carries."""
        groups: dict[str, list[Topic]] = {}
        for topic in self.store.list_topics():
            for label in topic.labels:
                if label.startswith(prefix):
                    groups.setdefault(label, []).append(topic)
        return dict(sorted(groups.items()))

    def topics_for_thread(self, thread_id: str) -> list[Topic]:
        """A thread is a vector of topics: every outcome any of its claims updates."""
        return self._topics_by_ids(self.store.topic_ids_for_thread(thread_id))

    def topics_for_item(self, source: str, item_id: str) -> list[Topic]:
        return self._topics_by_ids(self.store.topic_ids_for_item(source, item_id))

    def _topics_by_ids(self, ids: Iterable[str]) -> list[Topic]:
        return [t for t in (self.store.get_topic(i) for i in dict.fromkeys(ids)) if t]

    def reviews(self, status: str | None = "open") -> list[ReviewItem]:
        return self.store.list_reviews(status)

    # ================================================================== labels & corrections
    async def label_topic(self, topic_id: str, *labels: str) -> None:
        async with self._lock:
            with self.store.transaction():
                self.store.add_topic_labels(self.store.resolve_topic_id(topic_id), labels)

    async def unlabel_topic(self, topic_id: str, *labels: str) -> None:
        async with self._lock:
            with self.store.transaction():
                self.store.remove_topic_labels(self.store.resolve_topic_id(topic_id), labels)

    async def add_aliases(self, topic_id: str, *aliases: str) -> None:
        async with self._lock:
            with self.store.transaction():
                topic = self._require_topic(topic_id)
                merged = sorted({*topic.aliases, *aliases})
                vec = (await self._vectors([" ".join([topic.title, topic.scope or "", *merged])]))[0]
                self.store.update_topic(topic.id, aliases=merged, embedding=vec)
                self.store.log_correction("add_aliases", {"topic_id": topic.id, "aliases": list(aliases)})

    async def resolve_review(
        self, review_id: str, *, topic_id: str | None = None, new_topic_title: str | None = None,
        new_topic_scope: str | None = None,
    ) -> tuple[str, str]:
        """Resolve an ambiguous routing by choosing a topic (or creating one). Returns (topic_id, event_id)."""
        async with self._lock:
            with self.store.transaction():
                review = self.store.get_review(review_id)
                if review is None or review.status != "open" or review.stage != "topic":
                    raise ValueError(f"{review_id} is not an open topic review.")
                claim = self._require_claim(review.claim_id)
                if topic_id:
                    target = self._require_topic(topic_id).id
                else:
                    target = await self._create_topic(claim, new_topic_title, new_topic_scope, ())
                self.store.set_claim_topic(claim.id, target, "routed")
                event_id, action = await self._reconcile(self._require_claim(claim.id), target)
                resolution = {"topic_id": target, "event_id": event_id, "event_action": str(action)}
                self.store.close_review(review_id, resolution)
                self.store.log_correction("resolve_review", {"review_id": review_id, **resolution})
                return target, event_id

    async def reassign_claim(self, claim_id: str, topic_id: str) -> str:
        """Fix a wrong topic assignment; the claim is re-reconciled inside the target topic."""
        async with self._lock:
            with self.store.transaction():
                claim = self._require_claim(claim_id)
                target = self._require_topic(topic_id).id
                old_event = self.store.remove_evidence(claim.id)
                if old_event:
                    self.store.recompute_event(old_event)
                self.store.set_claim_topic(claim.id, target, "routed")
                event_id, _ = await self._reconcile(self._require_claim(claim.id), target)
                self.store.log_correction(
                    "reassign_claim", {"claim_id": claim.id, "from_topic": claim.topic_id, "to_topic": target}
                )
                return event_id

    async def split_claim(self, claim_id: str) -> str:
        """Fix a false event merge: move the claim's evidence into its own new event."""
        async with self._lock:
            with self.store.transaction():
                claim = self._require_claim(claim_id)
                if not claim.topic_id:
                    raise ValueError("Claim is not routed to a topic.")
                old_event = self.store.remove_evidence(claim.id)
                if old_event:
                    self.store.recompute_event(old_event)
                event_id = self.store.insert_event(claim.topic_id, claim)
                self.store.add_evidence(event_id, claim.id, EvidenceRole.ORIGIN, claim.detail)
                self.store.relink_claim(claim.id)
                self.store.recompute_event(event_id)
                self.store.log_correction("split_claim", {"claim_id": claim.id, "from_event": old_event, "to_event": event_id})
                return event_id

    async def merge_events(self, keep_id: str, drop_id: str) -> None:
        """Fix a missed duplicate: fold `drop_id`'s evidence and links into `keep_id`."""
        async with self._lock:
            with self.store.transaction():
                self._merge_events(keep_id, drop_id)

    def _merge_events(self, keep_id: str, drop_id: str) -> None:
        keep, drop = self._require_event(keep_id), self._require_event(drop_id)
        if keep.id == drop.id:
            return
        if not keep.active or not drop.active:
            raise ValueError("Only active events can be merged.")
        self.store.move_evidence(drop.id, keep.id)
        self.store.redirect_links(drop.id, keep.id)
        self.store.set_event_flags(drop.id, merged_into=keep.id)
        self.store.recompute_event(drop.id)
        self.store.recompute_event(keep.id)
        self.store.log_correction("merge_events", {"keep": keep.id, "drop": drop.id})

    async def resolve_event_review(self, review_id: str, *, merge_into: str | None = None) -> None:
        """Keep an uncertain event separate, or confirm that it duplicates an active candidate."""
        async with self._lock:
            with self.store.transaction():
                review = self.store.get_review(review_id)
                if not review or review.stage != "event" or review.status != "open":
                    raise ValueError("Not an open event review")
                if merge_into:
                    if merge_into not in review.candidates:
                        raise ValueError("Choose a reviewed candidate")
                    self._merge_events(merge_into, self.store.event_id_for_claim(review.claim_id) or "")
                self.store.close_review(review_id, {"merge_into": merge_into})

    async def resolve_entity_review(self, review_id: str, entity_id: str) -> None:
        async with self._lock:
            with self.store.transaction():
                review = self.store.get_review(review_id)
                if not review or review.stage != "entity" or review.status != "open":
                    raise ValueError("Not an open entity review")
                self.store.resolve_entity_review(review, entity_id)
                claim = self._require_claim(review.claim_id)
                if not claim.topic_id and claim.route_status == "review" and any(
                    r.role == Role.CONCERNS_OUTCOME for r in self.store.relationships(claim.id)
                ):
                    outcome = await self._route(claim)
                    if outcome.topic_id:
                        await self._reconcile(self._require_claim(claim.id), outcome.topic_id)

    async def correct_role(self, relationship_id: str, role: Role | str) -> None:
        async with self._lock:
            with self.store.transaction():
                self.store.correct_role(relationship_id, Role(role))

    async def merge_topics(self, keep_id: str, drop_id: str) -> None:
        """Fix a split outcome: everything in `drop_id` moves to `keep_id`; `drop_id` resolves to `keep_id` forever."""
        async with self._lock:
            with self.store.transaction():
                keep, drop = self._require_topic(keep_id), self._require_topic(drop_id)
                if keep.id == drop.id:
                    return
                aliases = {*keep.aliases, *drop.aliases, drop.title} - {keep.title}
                vec = (await self._vectors([" ".join([keep.title, keep.scope or "", *sorted(aliases)])]))[0]
                self.store.update_topic(
                    keep.id, aliases=aliases, ticket_refs=[*keep.ticket_refs, *drop.ticket_refs], embedding=vec
                )
                self.store.merge_topic_rows(keep.id, drop.id)
                self.store.log_correction("merge_topics", {"keep": keep.id, "drop": drop.id})

    async def resolve_conflict(self, link_id: str, *, keep_event_id: str | None = None) -> None:
        """Close a conflict. If `keep_event_id` is given, the other side is dismissed (kept for audit, hidden in views)."""
        async with self._lock:
            with self.store.transaction():
                link = self.store.get_link(link_id)
                if link is None or link.relation != "conflicts_with":
                    raise ValueError(f"Unknown conflict {link_id}.")
                if keep_event_id is not None:
                    if keep_event_id not in (link.from_event, link.to_event):
                        raise ValueError("keep_event_id must be one side of the conflict.")
                    loser = link.to_event if keep_event_id == link.from_event else link.from_event
                    self.store.set_event_flags(loser, dismissed=True)
                    self.store.recompute_event(loser)
                self.store.resolve_link(link.id)
                self.store.log_correction("resolve_conflict", {"link_id": link.id, "keep": keep_event_id})

    def _require_claim(self, claim_id: str) -> Claim:
        claim = self.store.get_claim(claim_id)
        if claim is None:
            raise KeyError(f"Unknown claim {claim_id}")
        return claim

    def _require_topic(self, topic_id: str) -> Topic:
        topic = self.store.get_topic(topic_id)
        if topic is None:
            raise KeyError(f"Unknown topic {topic_id}")
        return topic

    def _require_event(self, event_id: str) -> Event:
        event = self.store.get_event(event_id)
        if event is None:
            raise KeyError(f"Unknown event {event_id}")
        return event

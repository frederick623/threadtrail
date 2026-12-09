"""Labeled fixtures and oracle stages for evaluating retrieval, storage, and replay without an LLM.

Fixture JSON layout::

    {
      "topics":  {"<topic label>": {"title": "...", "aliases": ["..."]}},
      "records": [
        {"source": "...", "item_id": "...", "revision": 1, "recorded_at": "...", "text": "...",
         "thread_id": "...", "link": "...", "ticket_refs": [], "labels": [],
         "claims": [{"quote": "...", "subject": "...", "assertion": "...", "kind": "...", "modality": "...",
                     "scope": null, "effective_at": null, "detail": null,
                     "expect": {"topic": "<topic label or ?>", "event": "<event label>",
                                "relation": "enrichment", "conflicts_with": "<event label>",
                                "resolves": ["<event label>"]}}]}
      ]
    }

`expect.topic` (routing) and `expect.event` (event relationship) are labeled independently so failures can be
diagnosed separately. A topic label of "?" means the claim is expected to go to review.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .models import (
    Certainty,
    Claim,
    ClaimDraft,
    ClaimKind,
    Event,
    EventAction,
    EventDecision,
    Modality,
    SourceRecord,
    Topic,
    TopicAction,
    TopicCandidate,
    TopicDecision,
    safe_utc_iso,
)
from .store import TrackerStore

AMBIGUOUS_LABEL = "?"


@dataclass
class ExpectedClaim:
    draft: ClaimDraft
    topic: str
    event: str


@dataclass
class FixtureRecord:
    record: SourceRecord
    expected: list[ExpectedClaim] = field(default_factory=list)


@dataclass
class Fixture:
    topics: dict[str, dict[str, Any]]
    records: list[FixtureRecord]

    @property
    def source_records(self) -> list[SourceRecord]:
        return [r.record for r in self.records]


def load_fixture(path: str | Path) -> Fixture:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    records: list[FixtureRecord] = []
    for raw in data["records"]:
        record = SourceRecord(
            source=raw["source"],
            item_id=raw["item_id"],
            revision=str(raw.get("revision", 1)),
            recorded_at=raw["recorded_at"],
            text=raw["text"],
            link=raw.get("link"),
            thread_id=raw.get("thread_id"),
            ticket_refs=tuple(raw.get("ticket_refs", [])),
            labels=tuple(raw.get("labels", [])),
        )
        expected = []
        for c in raw.get("claims", []):
            expect = dict(c.get("expect", {}))
            draft = ClaimDraft(
                subject=c.get("subject") or c["assertion"],
                assertion=c["assertion"],
                quote=c["quote"],
                kind=ClaimKind(c.get("kind", "info")),
                modality=Modality(c.get("modality", "reported")),
                scope=c.get("scope"),
                effective_at=safe_utc_iso(c.get("effective_at")),
                certainty=Certainty(c.get("certainty", "confirmed")),
                detail=c.get("detail"),
                extra=expect,
            )
            expected.append(ExpectedClaim(draft, expect.get("topic", AMBIGUOUS_LABEL), expect.get("event", "")))
        records.append(FixtureRecord(record, expected))
    return Fixture(data.get("topics", {}), records)


class OracleExtractor:
    """Returns the fixture's labeled claims for each record."""

    def __init__(self, fixture: Fixture) -> None:
        self._by_key = {fr.record.key: fr.expected for fr in fixture.records}

    async def extract(self, record: SourceRecord) -> list[ClaimDraft]:
        return [replace(e.draft, extra=dict(e.draft.extra)) for e in self._by_key.get(record.key, [])]


class OracleTopicJudge:
    """A perfect judge limited to the candidates retrieval surfaced, so retrieval misses show up as topic splits."""

    def __init__(self, store: TrackerStore, topics: dict[str, dict[str, Any]]) -> None:
        self.store = store
        self.topics = topics

    def _labels(self, topic_id: str) -> set[str]:
        return {c.extra.get("topic") for c in self.store.claims() if c.topic_id == topic_id}

    async def decide(self, claim: Claim, candidates: list[TopicCandidate]) -> TopicDecision:
        label = claim.extra.get("topic", AMBIGUOUS_LABEL)
        if label == AMBIGUOUS_LABEL:
            return TopicDecision(
                TopicAction.AMBIGUOUS, reason="fixture: ambiguous", candidate_ids=tuple(c.topic.id for c in candidates)
            )
        for cand in candidates:
            if label in self._labels(cand.topic.id):
                return TopicDecision(TopicAction.EXISTING, topic_id=cand.topic.id, reason="fixture label match")
        meta = self.topics.get(label, {})
        return TopicDecision(
            TopicAction.NEW,
            reason="fixture: no candidate carries this label",
            title=meta.get("title") or claim.subject,
            scope=meta.get("scope"),
            aliases=tuple(meta.get("aliases", [])),
        )


class OracleEventJudge:
    def __init__(self, store: TrackerStore) -> None:
        self.store = store

    def _expects(self, event: Event) -> list[dict[str, Any]]:
        return [c.extra for c in self.store.claims_for_event(event.id) if not c.superseded]

    async def decide(self, claim: Claim, topic: Topic, candidates: list[Event]) -> EventDecision:
        exp = claim.extra
        label = exp.get("event")
        resolves = tuple(
            e.id for e in candidates if any(x.get("event") in exp.get("resolves", []) for x in self._expects(e))
        )
        resolved_by = tuple(
            e.id for e in candidates if any(label in x.get("resolves", []) for x in self._expects(e))
        )
        for e in candidates:
            if any(x.get("event") == label for x in self._expects(e)):
                action = EventAction.ENRICHMENT if exp.get("relation") == "enrichment" else EventAction.DUPLICATE
                return EventDecision(action, e.id, "fixture label match", claim.detail, resolves, resolved_by)
        for e in candidates:
            xs = self._expects(e)
            if (exp.get("conflicts_with") and any(x.get("event") == exp["conflicts_with"] for x in xs)) or any(
                x.get("conflicts_with") == label for x in xs
            ):
                return EventDecision(EventAction.CONFLICT, e.id, "fixture conflict", None, resolves, resolved_by)
        return EventDecision(EventAction.NEW, None, "fixture: new", None, resolves, resolved_by)

"""Evaluate labeled routing, event matching, reviews, and arrival-order independence."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Any

from .fixtures import AMBIGUOUS_LABEL, ExpectedClaim, Fixture
from .models import Claim, revision_rank
from .store import TrackerStore
from .text import normalize_for_match
from .view import Assertion, build_view


@dataclass
class EvalReport:
    expected_claims: int
    matched_claims: int
    unexpected_claims: int
    review_volume: int
    routing_accuracy: float
    false_topic_merges: int  # claim pairs with different expected topics routed to one topic
    topic_splits: int  # claim pairs with the same expected topic routed to different topics
    false_event_merges: int  # claim pairs with different expected events attached to one event
    missed_duplicates: int  # claim pairs with the same expected event left in different events

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _quotes_match(a: str, b: str) -> bool:
    na, nb = normalize_for_match(a).strip(" ."), normalize_for_match(b).strip(" .")
    return bool(na and nb) and (na in nb or nb in na)


def _latest_expected(fixture: Fixture) -> dict[tuple[str, str, str], list[ExpectedClaim]]:
    latest: dict[tuple[str, str], str] = {}
    for fr in fixture.records:
        key = (fr.record.source, fr.record.item_id)
        rank = revision_rank(fr.record.revision)
        latest[key] = max(latest.get(key, rank), rank)
    return {
        fr.record.key: fr.expected
        for fr in fixture.records
        if revision_rank(fr.record.revision) == latest[(fr.record.source, fr.record.item_id)]
    }


def match_claims(store: TrackerStore, fixture: Fixture) -> tuple[list[tuple[Claim, ExpectedClaim]], int, int]:
    """Pair stored active claims with expected claims by record key + quote overlap."""
    expected = _latest_expected(fixture)
    pairs: list[tuple[Claim, ExpectedClaim]] = []
    used: set[int] = set()
    unexpected = 0
    for claim in store.claims(active_only=True):
        options = expected.get((claim.source, claim.item_id, claim.revision), [])
        hit = next((e for e in options if id(e) not in used and _quotes_match(claim.quote, e.draft.quote)), None)
        if hit is None:
            unexpected += 1
            continue
        used.add(id(hit))
        pairs.append((claim, hit))
    total = sum(len(v) for v in expected.values())
    return pairs, total, unexpected


def evaluate(store: TrackerStore, fixture: Fixture) -> EvalReport:
    pairs, total, unexpected = match_claims(store, fixture)
    routed = [(c, e) for c, e in pairs if c.topic_id and e.topic != AMBIGUOUS_LABEL]
    topic_of = {c.id: store.resolve_topic_id(c.topic_id or "") for c, _ in routed}
    majority: dict[str, str] = {}
    for tid in set(topic_of.values()):
        counts = Counter(e.topic for c, e in routed if topic_of[c.id] == tid)
        majority[tid] = counts.most_common(1)[0][0]
    labeled = [e for _, e in pairs if e.topic != AMBIGUOUS_LABEL]
    correct = sum(1 for c, e in routed if majority[topic_of[c.id]] == e.topic)

    false_topic = splits = false_event = missed = 0
    event_of = {c.id: store.event_id_for_claim(c.id) for c, _ in routed}
    for (c1, e1), (c2, e2) in combinations(routed, 2):
        same_topic = topic_of[c1.id] == topic_of[c2.id]
        if same_topic and e1.topic != e2.topic:
            false_topic += 1
        elif not same_topic and e1.topic == e2.topic:
            splits += 1
        if e1.event and e2.event:
            same_event = event_of[c1.id] is not None and event_of[c1.id] == event_of[c2.id]
            if same_event and e1.event != e2.event:
                false_event += 1
            elif not same_event and e1.event == e2.event:
                missed += 1

    return EvalReport(
        expected_claims=total,
        matched_claims=len(pairs),
        unexpected_claims=unexpected,
        review_volume=len(store.list_reviews("open")),
        routing_accuracy=round(correct / len(labeled), 4) if labeled else 1.0,
        false_topic_merges=false_topic,
        topic_splits=splits,
        false_event_merges=false_event,
        missed_duplicates=missed,
    )


def _evidence_key(a: Assertion | None) -> frozenset[tuple[str, str, str, str]] | None:
    if a is None:
        return None
    return frozenset((e.source, e.item_id, e.revision, normalize_for_match(e.quote)) for e in a.evidence)


def signature(store: TrackerStore) -> frozenset[Any]:
    """Canonical structure of all topic views that ignores ids, titles and arrival order.

    Two runs over the same records (in any order) should produce equal signatures.
    """
    topics = []
    for topic in store.list_topics():
        view = build_view(store, topic.id)
        if not view.timeline:
            continue
        topics.append(
            (
                frozenset(_evidence_key(a) for a in view.timeline),
                _evidence_key(view.current_state),
                _evidence_key(view.last_meaningful_change),
                frozenset(_evidence_key(b) for b in view.blockers),
                _evidence_key(view.next_action),
                frozenset(frozenset({_evidence_key(c.a), _evidence_key(c.b)}) for c in view.conflicts),
            )
        )
    reviews = frozenset(
        (claim.source, claim.item_id, normalize_for_match(claim.quote))
        for claim in (store.get_claim(r.claim_id) for r in store.list_reviews("open"))
        if claim
    )
    return frozenset([("topics", frozenset(topics)), ("reviews", reviews)])

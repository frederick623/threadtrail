"""Domain model for threadtrail: source revisions, claims, topics, events, evidence, and review items."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


class ClaimKind(StrEnum):
    MILESTONE = "milestone"
    BLOCKER = "blocker"
    DECISION = "decision"
    STATE_CHANGE = "state_change"
    QUESTION = "question"
    INFO = "info"


class Modality(StrEnum):
    REPORTED = "reported"
    PLANNED = "planned"
    REQUESTED = "requested"


class Certainty(StrEnum):
    CONFIRMED = "confirmed"
    LIKELY = "likely"
    UNCERTAIN = "uncertain"


class Attribution(StrEnum):
    ORIGINAL = "original"
    QUOTED = "quoted"
    FORWARDED = "forwarded"


class TopicAction(StrEnum):
    EXISTING = "existing_topic"
    NEW = "new_topic"
    AMBIGUOUS = "ambiguous"


class EventAction(StrEnum):
    DUPLICATE = "duplicate"
    ENRICHMENT = "enrichment"
    NEW = "new_event"
    CONFLICT = "conflict"
    UNCERTAIN = "uncertain"


class EntityKind(StrEnum):
    OUTCOME = "outcome"
    PROJECT = "project"
    SYSTEM = "system"
    PERSON = "person"


class Role(StrEnum):
    CONCERNS_OUTCOME = "concerns_outcome"
    CONCERNS_PROJECT = "concerns_project"
    AFFECTS_SYSTEM = "affects_system"
    REPORTED_BY = "reported_by"
    ASSIGNED_TO = "assigned_to"
    OWNS_PROJECT = "owns_project"
    TRACKS_OUTCOME = "tracks_outcome"


# (subject kind, target kind); None denotes the event supported by this claim.
ENDPOINTS = {
    Role.CONCERNS_OUTCOME: (None, EntityKind.OUTCOME),
    Role.CONCERNS_PROJECT: (None, EntityKind.PROJECT),
    Role.AFFECTS_SYSTEM: (None, EntityKind.SYSTEM),
    Role.REPORTED_BY: (None, EntityKind.PERSON),
    Role.ASSIGNED_TO: (None, EntityKind.PERSON),
    Role.OWNS_PROJECT: (EntityKind.PERSON, EntityKind.PROJECT),
    Role.TRACKS_OUTCOME: (EntityKind.PROJECT, EntityKind.OUTCOME),
}


@dataclass(frozen=True)
class Entity:
    id: str
    kind: EntityKind
    name: str
    aliases: tuple[str, ...] = ()
    external_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", EntityKind(self.kind))
        object.__setattr__(self, "aliases", tuple(self.aliases))
        object.__setattr__(self, "external_ids", tuple(self.external_ids))


@dataclass(frozen=True)
class Relationship:
    """An edge asserted by this claim; references may be IDs, external IDs or aliases."""

    role: Role
    target: str
    subject: str | None = None
    valid_from: str | None = None
    valid_to: str | None = None

    def __post_init__(self) -> None:
        role = Role(self.role)
        if not self.target or bool(self.subject) != (ENDPOINTS[role][0] is not None):
            raise ValueError(f"Invalid endpoints for {role}")
        object.__setattr__(self, "role", role)
        for key in ("valid_from", "valid_to"):
            object.__setattr__(self, key, to_utc_iso(getattr(self, key)))
        if self.valid_from and self.valid_to and self.valid_from > self.valid_to:
            raise ValueError("valid_from must not be after valid_to")


@dataclass(frozen=True)
class SupportedRelationship:
    id: str
    claim_id: str
    role: Role
    target_id: str
    subject_id: str | None
    valid_from: str | None
    valid_to: str | None

    def applies_at(self, at: str) -> bool:
        return (not self.valid_from or self.valid_from <= at) and (not self.valid_to or at < self.valid_to)


class EvidenceRole(StrEnum):
    ORIGIN = "origin"
    DUPLICATE = "duplicate"
    ENRICHMENT = "enrichment"


SUPPORT_ROLES = (EvidenceRole.ORIGIN, EvidenceRole.DUPLICATE)


def to_utc_iso(value: str | datetime | None) -> str | None:
    """Normalize an ISO 8601 string or datetime to a sortable UTC ISO string (seconds precision)."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat(timespec="seconds")


def safe_utc_iso(value: Any) -> str | None:
    """Like `to_utc_iso` but returns None for unparseable input (used for LLM-provided times)."""
    try:
        return to_utc_iso(value)
    except (TypeError, ValueError):
        return None


def revision_rank(revision: str) -> str:
    """Sortable text key for revisions: numeric revisions compare numerically, others lexically."""
    rev = str(revision).strip()
    return f"{int(rev):020d}" if rev.isdigit() else rev


@dataclass(frozen=True)
class SourceRecord:
    """One normalized revision of a source item (mail, chat message, ticket, ...)."""

    source: str
    item_id: str
    revision: str
    recorded_at: str
    text: str
    link: str | None = None
    thread_id: str | None = None
    ticket_refs: tuple[str, ...] = ()
    labels: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict, hash=False, compare=False)

    def __post_init__(self) -> None:
        if not self.source or not self.item_id:
            raise ValueError("SourceRecord requires non-empty source and item_id.")
        recorded_at = to_utc_iso(self.recorded_at)
        if self.revision is None or not str(self.revision).strip() or not recorded_at:
            raise ValueError("SourceRecord requires a revision and a timestamp.")
        object.__setattr__(self, "revision", str(self.revision))
        object.__setattr__(self, "recorded_at", recorded_at)
        object.__setattr__(self, "ticket_refs", tuple(self.ticket_refs))
        object.__setattr__(self, "labels", tuple(self.labels))

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.source, self.item_id, self.revision)

    @classmethod
    def from_text(cls, text: str, *, source: str = "text", item_id: str | None = None, revision: str | int = "1",
                  timestamp: str | datetime | None = None, link: str | None = None, thread_id: str | None = None,
                  author: str | None = None) -> SourceRecord:
        """Wrap bare text. Without an item_id the content identifies the item, so replaying it is a no-op;
        without a timestamp it is taken as reported now."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Nothing to ingest: text is empty.")
        return cls(source=source, item_id=item_id or hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
                   revision=str(revision), recorded_at=timestamp or datetime.now(UTC), text=text, link=link,
                   thread_id=thread_id, metadata={"author": author} if author else {})

    @classmethod
    def from_mapping(cls, record: Mapping[str, Any]) -> SourceRecord:
        """Accept normalized input using either timestamp or recorded_at; preserve optional source context."""
        metadata = dict(record.get("metadata", {}))
        metadata.update({k: record[k] for k in ("author", "quoted_records") if k in record})
        return cls(source=record["source"], item_id=record["item_id"], revision=record["revision"],
                   recorded_at=record["recorded_at"] if "recorded_at" in record else record["timestamp"],
                   text=record["text"], link=record.get("link"), thread_id=record.get("thread_id"),
                   ticket_refs=tuple(record.get("ticket_refs", ())), labels=tuple(record.get("labels", ())),
                   metadata=metadata)


@dataclass
class ClaimDraft:
    """Extractor output: one atomic assertion, not yet validated or stored."""

    subject: str
    assertion: str
    quote: str
    kind: ClaimKind = ClaimKind.INFO
    modality: Modality = Modality.REPORTED
    scope: str | None = None
    effective_at: str | None = None
    certainty: Certainty = Certainty.CONFIRMED
    attribution: Attribution = Attribution.ORIGINAL
    detail: str | None = None
    ticket_refs: tuple[str, ...] = ()
    labels: tuple[str, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)
    relationships: tuple[Relationship, ...] = ()
    event_key: str | None = None
    resolves: tuple[str, ...] = ()
    conflicts_with: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Accept plain strings for enums and `(role, target[, subject])` tuples for relationships."""
        self.kind, self.modality = ClaimKind(self.kind), Modality(self.modality)
        self.certainty, self.attribution = Certainty(self.certainty), Attribution(self.attribution)
        self.relationships = tuple(r if isinstance(r, Relationship) else Relationship(*r) for r in self.relationships)
        for name in ("ticket_refs", "labels", "resolves", "conflicts_with"):
            setattr(self, name, tuple(getattr(self, name)))


@dataclass
class Claim:
    id: str
    record_id: str
    ordinal: int
    source: str
    item_id: str
    revision: str
    recorded_at: str
    thread_id: str | None
    link: str | None
    subject: str
    assertion: str
    quote: str
    kind: ClaimKind
    modality: Modality
    scope: str | None
    effective_at: str | None
    certainty: Certainty
    attribution: Attribution
    detail: str | None
    ticket_refs: tuple[str, ...]
    labels: tuple[str, ...]
    extra: dict[str, Any]
    topic_id: str | None
    route_status: str  # pending | routed | review
    superseded: bool
    embedding: list[float] | None = None
    event_key: str | None = None

    @property
    def text(self) -> str:
        return " ".join(p for p in (self.subject, self.assertion, self.scope or "", self.quote) if p)


@dataclass
class Topic:
    id: str
    title: str
    scope: str | None
    aliases: tuple[str, ...]
    ticket_refs: tuple[str, ...]
    labels: tuple[str, ...]
    created_at: str
    merged_into: str | None = None

    @property
    def descriptor(self) -> str:
        return " ".join([self.title, self.scope or "", *self.aliases, *self.ticket_refs]).strip()


@dataclass(frozen=True)
class Evidence:
    claim_id: str
    role: EvidenceRole
    source: str
    item_id: str
    revision: str
    link: str | None
    quote: str
    attribution: Attribution
    recorded_at: str
    effective_at: str | None
    superseded: bool
    detail: str | None = None
    topic_id: str | None = None
    event_key: str | None = None


@dataclass
class Event:
    id: str
    topic_id: str
    kind: ClaimKind
    modality: Modality
    subject: str
    assertion: str
    scope: str | None
    certainty: Certainty
    effective_at: str | None
    sort_at: str
    active: bool
    dismissed: bool
    merged_into: str | None
    evidence: list[Evidence] = field(default_factory=list)
    event_keys: tuple[str, ...] = ()

    @property
    def support(self) -> list[Evidence]:
        return [e for e in self.evidence if e.role in SUPPORT_ROLES and not e.superseded]

    @property
    def details(self) -> list[str]:
        return list(dict.fromkeys(e.detail for e in self.evidence if not e.superseded and e.detail))


@dataclass(frozen=True)
class EventLink:
    id: str
    from_event: str
    to_event: str
    relation: str  # resolves | conflicts_with
    resolved: bool


@dataclass
class ReviewItem:
    id: str
    claim_id: str
    stage: str  # topic | entity | event
    candidates: list[str]
    reason: str
    status: str  # open | resolved | obsolete
    resolution: dict[str, Any]
    created_at: str


@dataclass
class TopicCandidate:
    topic: Topic
    signals: tuple[str, ...]  # ticket | alias | thread | semantic | event_semantic
    score: float
    recent_events: list[str] = field(default_factory=list)


@dataclass
class TopicDecision:
    action: TopicAction
    topic_id: str | None = None
    reason: str = ""
    title: str | None = None
    scope: str | None = None
    aliases: tuple[str, ...] = ()
    candidate_ids: tuple[str, ...] = ()


@dataclass
class EventDecision:
    action: EventAction
    event_id: str | None = None
    reason: str = ""
    detail: str | None = None
    resolves: tuple[str, ...] = ()
    resolved_by: tuple[str, ...] = ()
    candidate_ids: tuple[str, ...] = ()


@dataclass
class ClaimOutcome:
    claim_id: str
    topic_id: str | None
    event_id: str | None
    topic_action: TopicAction | None
    event_action: EventAction | None
    review_id: str | None = None


@dataclass
class IngestResult:
    record_key: tuple[str, str, str]
    status: str  # processed | skipped | stale
    claims: list[ClaimOutcome] = field(default_factory=list)
    rejected: list[tuple[ClaimDraft, str]] = field(default_factory=list)
    superseded_claims: int = 0

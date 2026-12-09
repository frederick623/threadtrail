"""Derive evidence-backed timelines and progress from supported events."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any

from .models import SUPPORT_ROLES, Attribution, Certainty, ClaimKind, Entity, EntityKind, Event, Evidence, Modality, Role, Topic
from .store import TrackerStore

STATE_KINDS = {ClaimKind.STATE_CHANGE, ClaimKind.MILESTONE, ClaimKind.DECISION}
NON_CHANGE_KINDS = {ClaimKind.QUESTION, ClaimKind.INFO}
UNKNOWN = "unknown"


@dataclass
class ViewReason:
    role: Role
    evidence: tuple[Evidence, ...]
    relationship_ids: tuple[str, ...] = ()
    via: tuple[str, ...] = ()


@dataclass
class Assertion:
    """One displayed statement, always backed by evidence."""

    event_id: str
    text: str
    kind: ClaimKind
    modality: Modality
    certainty: Certainty
    at: str
    time_basis: str  # effective | recorded
    evidence: list[Evidence]
    details: list[str] = field(default_factory=list)
    reasons: list[ViewReason] = field(default_factory=list)

    @property
    def confirmations(self) -> int:
        """Distinct independent sources; quoted/forwarded copies are provenance, not confirmation."""
        return len({(e.source, e.item_id) for e in self.evidence if e.attribution == Attribution.ORIGINAL and e.role in SUPPORT_ROLES})


@dataclass
class Conflict:
    link_id: str
    a: Assertion
    b: Assertion


@dataclass
class ProgressView:
    topic: Topic
    current_state: Assertion | None
    last_meaningful_change: Assertion | None
    blockers: list[Assertion]
    next_action: Assertion | None
    conflicts: list[Conflict]
    timeline: list[Assertion]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key in ("current_state", "last_meaningful_change", "next_action"):
            if data[key] is None:
                data[key] = UNKNOWN
        return data

    def render_markdown(self) -> str:
        refs: dict[tuple[str, str, str], int] = {}
        links: dict[tuple[str, str, str], str | None] = {}

        def mark(e: Evidence) -> str:
            key = (e.source, e.item_id, e.revision)
            refs.setdefault(key, len(refs) + 1)
            links[key] = e.link
            suffix = "" if e.attribution == Attribution.ORIGINAL else f" ({e.attribution})"
            return f"[{refs[key]}]{suffix}"

        def cite(a: Assertion) -> str:
            marks = " ".join(mark(e) for e in a.evidence if e.role != "enrichment")
            details = [f"{e.detail} {mark(e)}" for e in a.evidence if e.detail]
            reasons = [f"{r.role} {' '.join(mark(e) for e in r.evidence)}" for r in a.reasons]
            suffix = "; ".join(details + reasons)
            return f"{a.text} {marks}" + (f" ({suffix})" if suffix else "")

        def line(label: str, a: Assertion | None) -> str:
            return f"- **{label}:** {cite(a) if a else UNKNOWN}"

        out = [f"## {self.topic.title}"]
        if self.topic.labels:
            out.append("Labels: " + ", ".join(self.topic.labels))
        out += [line("Current state", self.current_state), line("Last meaningful change", self.last_meaningful_change)]
        out.append("- **Blockers:** " + ("none" if not self.blockers else ""))
        out += [f"  - {cite(b)}" for b in self.blockers]
        out.append(line("Next action", self.next_action))
        if self.conflicts:
            out.append("- **Unresolved conflicts:**")
            out += [f"  - {cite(c.a)} vs {cite(c.b)}" for c in self.conflicts]
        out += ["", "### Timeline", *[f"- {a.at}: {cite(a)}" for a in self.timeline], ""]
        for key, n in refs.items():
            label = f"{key[0]}:{key[1]} rev {key[2]}"
            out.append(f"[{n}] [{label}]({links[key]})" if links[key] else f"[{n}] {label}")
        return "\n".join(out)


@dataclass
class ThreadView:
    entity: Entity
    role: Role | None
    groups: dict[str, ProgressView]

    @property
    def timeline(self) -> list[Assertion]:
        unique = {a.event_id: a for group in self.groups.values() for a in group.timeline}
        return sorted(unique.values(), key=lambda a: (a.at, a.text, a.event_id))

    def render_markdown(self) -> str:
        return "\n\n".join([f"# {self.entity.name}", *(g.render_markdown() for g in self.groups.values())])


def _assertion(event: Event) -> Assertion:
    active = [e for e in event.evidence if not e.superseded]
    return Assertion(
        event_id=event.id,
        text=event.assertion,
        kind=event.kind,
        modality=event.modality,
        certainty=event.certainty,
        at=event.sort_at,
        time_basis="effective" if event.effective_at else "recorded",
        evidence=active,
        details=event.details,
    )


def _sort_key(event: Event) -> tuple[str, str, str, str]:
    first = min(((e.source, e.item_id) for e in event.support), default=("", ""))
    return (event.sort_at, *first, event.assertion)


def build_view(store: TrackerStore, topic_id: str) -> ProgressView:
    topic = store.get_topic(topic_id)
    if topic is None:
        raise KeyError(f"Unknown topic {topic_id}")
    return _progress(store, topic, store.events_for_topic(topic.id))


def _progress(store: TrackerStore, topic: Topic, selection: list[Event],
              reasons: dict[str, list[ViewReason]] | None = None) -> ProgressView:
    events = sorted(selection, key=_sort_key)
    by_id = {e.id: e for e in events}
    assertions = {e.id: _assertion(e) for e in events}
    if reasons:
        for eid, assertion in assertions.items():
            assertion.reasons = reasons[eid]
    links = store.links_for_events(list(by_id))
    resolved = {link.to_event for link in links if link.relation == "resolves"}

    reported = [e for e in events if e.modality == Modality.REPORTED]
    states = [e for e in reported if e.kind in STATE_KINDS or (e.kind == ClaimKind.BLOCKER and e.id not in resolved)]
    firm_states = [e for e in states if e.certainty != Certainty.UNCERTAIN] or states
    changes = [e for e in reported if e.kind not in NON_CHANGE_KINDS]
    blockers = [e for e in reported if e.kind == ClaimKind.BLOCKER and e.id not in resolved]
    plans = [e for e in events if e.modality in (Modality.PLANNED, Modality.REQUESTED) and e.id not in resolved]

    disputed = [link for link in links if link.relation == "conflicts_with" and not link.resolved]
    disputed_ids = {eid for link in disputed for eid in (link.from_event, link.to_event)}
    sides = {**assertions, **{e.id: _assertion(e) for e in store.events_by_ids(list(disputed_ids - by_id.keys()))}}
    conflicts = [Conflict(link.id, sides[link.from_event], sides[link.to_event]) for link in disputed]
    return ProgressView(
        topic=topic,
        current_state=assertions[firm_states[-1].id] if firm_states and firm_states[-1].id not in disputed_ids else None,
        last_meaningful_change=assertions[changes[-1].id] if changes else None,
        blockers=[assertions[b.id] for b in blockers],
        next_action=assertions[plans[0].id] if plans else None,
        conflicts=conflicts,
        timeline=list(assertions.values()),
    )


def validate_view_role(kind: EntityKind, role: Role | None) -> None:
    roles = {
        EntityKind.PROJECT: (Role.CONCERNS_PROJECT, Role.TRACKS_OUTCOME),
        EntityKind.OUTCOME: (Role.CONCERNS_OUTCOME,),
        EntityKind.SYSTEM: (Role.AFFECTS_SYSTEM,),
        EntityKind.PERSON: (Role.REPORTED_BY, Role.ASSIGNED_TO, Role.OWNS_PROJECT),
    }
    if role is not None and role not in roles[kind]:
        raise ValueError(f"{role} is not a {kind} view role")


def build_thread_view(store: TrackerStore, entity_id: str, role: Role | None) -> ThreadView:
    entity = store.get_entity(store.resolve_topic_id(entity_id))
    if entity is None:
        raise KeyError(entity_id)
    validate_view_role(entity.kind, role)
    events = store.active_events()
    evidence = {ev.claim_id: ev for event in events for ev in event.evidence if not ev.superseded}
    direct, tracks, owners = defaultdict(list), defaultdict(list), defaultdict(list)
    for edge in store.relationships():
        if edge.role == Role.TRACKS_OUTCOME:
            tracks[edge.target_id].append(edge)
        elif edge.role == Role.OWNS_PROJECT:
            owners[edge.target_id].append(edge)
        else:
            direct[edge.claim_id].append(edge)

    selected: dict[str, list[Event]] = defaultdict(list)
    reasons: dict[str, list[ViewReason]] = defaultdict(list)
    for event in events:
        outcomes: dict[str, list[ViewReason]] = defaultdict(list)
        projects: dict[str, list[ViewReason]] = defaultdict(list)
        matches = []
        for ev in event.evidence:
            if ev.superseded:
                continue
            explicit = set()
            for edge in direct[ev.claim_id]:
                if edge.role == Role.CONCERNS_OUTCOME:
                    explicit.add(edge.target_id)
                if not edge.applies_at(event.sort_at):
                    continue
                why = ViewReason(edge.role, (ev,), (edge.id,))
                if edge.role == Role.CONCERNS_OUTCOME:
                    outcomes[edge.target_id].append(why)
                elif edge.role == Role.CONCERNS_PROJECT:
                    projects[edge.target_id].append(why)
                elif edge.target_id == entity.id:
                    matches.append(why)
            if ev.topic_id and ev.topic_id not in explicit:
                outcomes[ev.topic_id].append(ViewReason(Role.CONCERNS_OUTCOME, (ev,)))

        for outcome_id, paths in outcomes.items():
            for edge in tracks[outcome_id]:
                if edge.subject_id and edge.applies_at(event.sort_at):
                    for path in paths:
                        projects[edge.subject_id].append(ViewReason(
                            edge.role, (*path.evidence, evidence[edge.claim_id]), (*path.relationship_ids, edge.id),
                            (outcome_id,)))
        if entity.kind == EntityKind.OUTCOME:
            matches.extend(outcomes.get(entity.id, []))
        elif entity.kind == EntityKind.PROJECT:
            matches.extend(projects.get(entity.id, []))
        elif entity.kind == EntityKind.PERSON and role in (None, Role.OWNS_PROJECT):
            for project_id, paths in projects.items():
                for edge in owners[project_id]:
                    if edge.subject_id == entity.id and edge.applies_at(event.sort_at):
                        for path in paths:
                            matches.append(ViewReason(edge.role, (*path.evidence, evidence[edge.claim_id]),
                                                      (*path.relationship_ids, edge.id), (*path.via, project_id)))
        reasons[event.id] = [why for why in matches if role is None or why.role == role]
        if reasons[event.id]:
            for tid in ([entity.id] if entity.kind == EntityKind.OUTCOME else outcomes or [event.topic_id]):
                selected[tid].append(event)

    groups = {}
    for tid, items in selected.items():
        topic = store.get_topic(tid)
        if topic:
            groups[tid] = _progress(store, topic, items, reasons)
    return ThreadView(entity, role, groups)

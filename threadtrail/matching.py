"""Conservative model-free decisions for structured claims. Retrieval signals are not proof of identity."""

from .models import Claim, Event, EventAction, EventDecision, Topic, TopicAction, TopicCandidate, TopicDecision
from .text import normalize_for_match as norm


class ExactTopicJudge:
    async def decide(self, claim: Claim, candidates: list[TopicCandidate]) -> TopicDecision:
        possible = [c.topic for c in candidates if "different_project" not in c.signals and not (
            c.topic.scope and claim.scope and norm(c.topic.scope) != norm(claim.scope)
        )]
        named = [t for t in possible if norm(claim.subject) in {norm(n) for n in (t.title, *t.aliases)}]
        ticket = [t for t in possible if set(claim.ticket_refs).intersection(t.ticket_refs)]
        matches = [t for t in named if t in ticket] or named or ticket
        if len(matches) == 1:
            return TopicDecision(TopicAction.EXISTING, matches[0].id)
        if matches:
            return TopicDecision(TopicAction.AMBIGUOUS, reason="Several outcomes match the supplied name or reference",
                                 candidate_ids=tuple(t.id for t in matches))
        return TopicDecision(TopicAction.NEW, title=claim.subject)


def different_context(claim: Claim, event: Event) -> bool:
    return bool(claim.modality != event.modality
                or (claim.scope and event.scope and norm(claim.scope) != norm(event.scope))
                or (claim.effective_at and event.effective_at and claim.effective_at != event.effective_at))


def different_occurrences(claim: Claim, event: Event) -> bool:
    return different_context(claim, event) or bool(claim.event_key and event.event_keys and claim.event_key not in event.event_keys)


class ExactEventJudge:
    async def decide(self, claim: Claim, topic: Topic, candidates: list[Event]) -> EventDecision:
        exact, possible = [], []
        for event in candidates:
            keyed = claim.event_key and claim.event_key in event.event_keys
            if different_occurrences(claim, event) or (claim.kind != event.kind and not (keyed and claim.detail)):
                continue
            same_subject = norm(claim.subject) == norm(event.subject)
            same_outcome = any(ev.topic_id == topic.id for ev in event.support)
            same_assertion = norm(claim.assertion) == norm(event.assertion)
            if not (keyed or same_subject):
                if same_assertion and (not claim.scope or not event.scope):
                    possible.append(event)
                continue
            if keyed or (same_outcome and same_assertion
                         and norm(claim.scope or "") == norm(event.scope or "") and claim.certainty == event.certainty):
                exact.append(event)
            elif same_outcome or norm(claim.assertion) == norm(event.assertion):
                possible.append(event)
        if len(exact) == 1:
            event = exact[0]
            action = EventAction.ENRICHMENT if claim.detail and claim.detail not in event.details else EventAction.DUPLICATE
            return EventDecision(action, event.id, detail=claim.detail)
        if exact or possible:
            return EventDecision(EventAction.UNCERTAIN, reason="Similar facts without a unique exact match",
                                 candidate_ids=tuple(e.id for e in exact or possible))
        return EventDecision(EventAction.NEW)

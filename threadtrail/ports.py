"""Optional interfaces for host applications to replace individual pipeline stages."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from .models import Claim, ClaimDraft, Event, EventDecision, SourceRecord, Topic, TopicCandidate, TopicDecision


@runtime_checkable
class JsonLLM(Protocol):
    """Any async LLM client returning parsed JSON for a prompt + JSON schema."""

    async def complete_json(self, task: str, messages: list[dict[str, str]], json_schema: dict[str, Any]) -> Any: ...


@runtime_checkable
class Embedder(Protocol):
    def embed(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]: ...


class ClaimExtractor(Protocol):
    async def extract(self, record: SourceRecord) -> list[ClaimDraft]: ...


class TopicJudge(Protocol):
    async def decide(self, claim: Claim, candidates: list[TopicCandidate]) -> TopicDecision: ...


class EventJudge(Protocol):
    async def decide(self, claim: Claim, topic: Topic, candidates: list[Event]) -> EventDecision: ...

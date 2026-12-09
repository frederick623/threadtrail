"""ThreadTrail: local, evidence-backed views of work across sources."""

from .evaluate import EvalReport, evaluate, signature
from .llm import LLMClaimExtractor, LLMEventJudge, LLMTopicJudge
from .local import LlamaCppLLM, SentenceTransformerEmbedder
from .models import (
    Attribution,
    Certainty,
    Claim,
    ClaimDraft,
    ClaimKind,
    Entity,
    EntityKind,
    Event,
    EventAction,
    EventDecision,
    Evidence,
    IngestResult,
    Modality,
    Relationship,
    ReviewItem,
    Role,
    SourceRecord,
    Topic,
    TopicAction,
    TopicCandidate,
    TopicDecision,
)
from .ports import ClaimExtractor, Embedder, EventJudge, JsonLLM, TopicJudge
from .store import TrackerStore
from .text import HashingEmbedder
from .tracker import Tracker, TrackerConfig
from .view import Assertion, Conflict, ProgressView, ThreadView, ViewReason

__version__ = "0.1.0"

__all__ = [
    "Assertion",
    "Attribution",
    "Certainty",
    "Claim",
    "ClaimDraft",
    "ClaimExtractor",
    "ClaimKind",
    "Conflict",
    "Embedder",
    "Entity",
    "EntityKind",
    "EvalReport",
    "Event",
    "EventAction",
    "EventDecision",
    "EventJudge",
    "Evidence",
    "HashingEmbedder",
    "IngestResult",
    "JsonLLM",
    "LLMClaimExtractor",
    "LLMEventJudge",
    "LLMTopicJudge",
    "LlamaCppLLM",
    "Modality",
    "ProgressView",
    "Relationship",
    "ReviewItem",
    "Role",
    "SentenceTransformerEmbedder",
    "SourceRecord",
    "Topic",
    "TopicAction",
    "TopicCandidate",
    "TopicDecision",
    "TopicJudge",
    "ThreadView",
    "Tracker",
    "TrackerConfig",
    "TrackerStore",
    "ViewReason",
    "evaluate",
    "signature",
]

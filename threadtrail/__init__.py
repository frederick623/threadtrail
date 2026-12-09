"""ThreadTrail: local, evidence-backed views of work across sources.

    tracker = Tracker("work.sqlite", llm=..., embedder=...)
    await tracker.ingest("The Acme rollout is blocked pending a certificate.", source="teams")

`Tracker` is the whole API for prose. The data classes below are only needed to supply structured input;
replaceable pipeline stages live in `threadtrail.ports`, `threadtrail.llm` and `threadtrail.local`.
"""

from .models import ClaimDraft, Entity, Relationship, SourceRecord
from .tracker import Tracker, TrackerConfig

__version__ = "0.1.0"

__all__ = ["ClaimDraft", "Entity", "Relationship", "SourceRecord", "Tracker", "TrackerConfig"]

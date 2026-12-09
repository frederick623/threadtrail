"""Evaluate lexical vs embedding retrieval and event comparison on the same labeled records."""

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from .evaluate import evaluate
from .fixtures import Fixture, OracleEventJudge, OracleExtractor, OracleTopicJudge, load_fixture
from .llm import LLMEventJudge
from .local import LlamaCppLLM, SentenceTransformerEmbedder
from .ports import Embedder, JsonLLM
from .store import TrackerStore
from .text import nearest
from .tracker import Tracker

DEFAULT_FIXTURE = Path(__file__).with_name("data") / "retrieval.json"


async def benchmark(fixture: Fixture, embedder: Embedder | None = None, llm: JsonLLM | None = None,
                    *, k: int = 3) -> dict[str, Any]:
    """Measure top-k retrieval before each ingest; never supply expected labels to the LLM."""
    known: dict[str, set[str]] = {}
    repeats = lexical = semantic = extra = 0
    with TrackerStore() as store:
        tracker = Tracker(store, extractor=OracleExtractor(fixture), topic_judge=OracleTopicJudge(store, fixture.topics),
                          event_judge=LLMEventJudge(llm) if llm else OracleEventJudge(store), embedder=embedder)
        for item in fixture.records:
            for expected in item.expected:
                targets = known.get(expected.event)
                if not targets:
                    continue
                repeats += 1
                d = expected.draft
                text = f"{d.subject} {d.assertion} {d.scope or ''}"
                hit = bool(targets.intersection(store.search_ids(f"{text} {d.quote}", k)))
                lexical += hit
                if embedder is not None:
                    query = embedder.embed([text])[0]  # the tracker compares claims symmetrically
                    ranked = [eid for eid, _ in nearest(store.event_claim_vectors(), query, k)]
                    found = bool(targets.intersection(ranked))
                    semantic += found
                    extra += found and not hit
            result = await tracker.ingest(item.record)
            for expected, outcome in zip(item.expected, result.claims, strict=True):
                if outcome.event_id and expected.event:
                    known.setdefault(expected.event, set()).add(outcome.event_id)
        return {
            "top_k": k, "repeated_facts": repeats, "fts_hits": lexical,
            "embedding_hits": semantic if embedder else None,
            "embedding_only_hits": extra if embedder else None,
            "event_judge": "local_llm" if llm else "fixture_oracle",
            "comparison": evaluate(store, fixture).as_dict(),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--embedding-model", type=Path)
    parser.add_argument("--llm-model", type=Path)
    parser.add_argument("--top-k", type=int, default=1)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    embedder = SentenceTransformerEmbedder(args.embedding_model) if args.embedding_model else None
    llm = LlamaCppLLM(args.llm_model) if args.llm_model else None
    result = asyncio.run(benchmark(load_fixture(args.fixture), embedder, llm, k=args.top_k))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from threadtrail import (
    ClaimDraft, ClaimKind, Entity, EntityKind, EventAction, LlamaCppLLM, Relationship, Role,
    SentenceTransformerEmbedder, SourceRecord, Tracker, signature,
)
from threadtrail.benchmark import DEFAULT_FIXTURE, benchmark
from threadtrail.fixtures import load_fixture


class FixtureVectors:
    """Deliberately put the labeled cross-vocabulary pair together; not a pretrained model."""

    def embed(self, texts, *, is_query=False):
        return [[1., 0.] if any(x in t.lower() for x in ("pending", "credentials")) else [0., 1.] for t in texts]


class RetrievalTests(unittest.IsolatedAsyncioTestCase):
    async def test_fixture_distinguishes_candidate_recall_from_comparison(self):
        fixture = load_fixture(DEFAULT_FIXTURE)
        baseline = await benchmark(fixture, k=1)
        self.assertEqual((baseline["repeated_facts"], baseline["fts_hits"], baseline["embedding_hits"]), (1, 0, None))
        combined = await benchmark(fixture, FixtureVectors(), k=1)
        self.assertEqual((combined["embedding_hits"], combined["embedding_only_hits"]), (1, 1))
        self.assertEqual(combined["comparison"]["false_event_merges"], 0)

        class MergeEverything:
            async def complete_json(self, task, messages, json_schema):
                return {"action": "duplicate", "event": "E1", "reason": "deliberately wrong"}

        poor = await benchmark(fixture, FixtureVectors(), MergeEverything(), k=1)
        self.assertGreater(poor["comparison"]["false_event_merges"], 0)

    async def test_global_fts_entity_and_semantic_candidates_are_not_automatic_merges(self):
        with Tracker() as tracker:
            await tracker.register_entity(Entity("sys", EntityKind.SYSTEM, "Payments"))

            async def ingest(subject, text, edges=()):
                record = SourceRecord("chat", subject, "1", "2025-03-01", text)
                draft = ClaimDraft(subject, text, text, ClaimKind.MILESTONE, relationships=edges)
                return (await tracker.ingest(record, claims=[draft])).claims[0]

            a = await ingest("Alpha", "Certificate pending", (Relationship(Role.AFFECTS_SYSTEM, "sys"),))
            b = await ingest("Beta", "Gateway accepted", (Relationship(Role.AFFECTS_SYSTEM, "sys"),))
            c = await ingest("Gamma", "Certificate ready")
            d = await ingest("Delta", "Credentials needed")
            self.assertEqual(len({x.event_id for x in (a, b, c, d)}), 4)

            def candidates(outcome):
                claim = tracker.store.get_claim(outcome.claim_id)
                return {e.id for e in tracker.event_candidates(claim, outcome.topic_id)}

            self.assertIn(a.event_id, candidates(b))
            self.assertIn(a.event_id, candidates(c))
            self.assertNotIn(a.event_id, candidates(d))
            before = signature(tracker.store)
            tracker.embedder = FixtureVectors()
            await tracker.rebuild_embeddings()
            self.assertIn(a.event_id, candidates(d))
            self.assertEqual(signature(tracker.store), before)

    async def test_resolution_arriving_first_and_scope_sensitive_conflicts(self):
        with Tracker() as tracker:
            async def add(key, kind, scope, **refs):
                text = f"{key} in {scope}"
                record = SourceRecord("jira", key, "1", "2025-03-01", text)
                return (await tracker.ingest(record, claims=[ClaimDraft(
                    "Deployment", text, text, kind, scope=scope, event_key=key, **refs)])).claims[0]

            await add("resolved", ClaimKind.STATE_CHANGE, "prod", resolves=("block",))
            block = await add("block", ClaimKind.BLOCKER, "prod")
            self.assertEqual(tracker.view(block.topic_id).blockers, [])
            await add("staging-failed", ClaimKind.STATE_CHANGE, "staging", conflicts_with=("resolved",))
            self.assertEqual(tracker.view(block.topic_id).conflicts, [])

    async def test_reciprocal_disagreement_is_reviewed_once_not_merged(self):
        with Tracker() as tracker:
            for key, contrary, text in (("up", "down", "Live"), ("down", "up", "Not live")):
                record = SourceRecord("ops", key, "1", "2025-03-01", text)
                draft = ClaimDraft("Release", text, text, ClaimKind.STATE_CHANGE,
                                   event_key=key, conflicts_with=(contrary,))
                result, = (await tracker.ingest(record, claims=[draft])).claims
            self.assertEqual(result.event_action, EventAction.CONFLICT)
            view = tracker.view(result.topic_id)
            conflict, = view.conflicts
            self.assertEqual(len(view.timeline), 2)
            self.assertIsNone(view.current_state)
            await tracker.resolve_conflict(conflict.link_id)
            self.assertEqual(tracker.view(result.topic_id).conflicts, [])

    async def test_ambiguous_explicit_outcome_waits_for_identity_review(self):
        with Tracker() as tracker:
            for name in ("red", "blue"):
                await tracker.register_entity(Entity(name, EntityKind.OUTCOME, name, aliases=("Rollout",)))
            record = SourceRecord("mail", "r", "1", "2025-01-01", "Ready for rollout")
            draft = ClaimDraft("red", "Ready", record.text, relationships=(Relationship(Role.CONCERNS_OUTCOME, "Rollout"),))
            outcome, = (await tracker.ingest(record, claims=[draft])).claims
            self.assertIsNone(outcome.event_id)
            review, = tracker.reviews()
            self.assertEqual(set(review.candidates), {"red", "blue"})
            await tracker.resolve_entity_review(review.id, "blue")
            self.assertEqual(tracker.view("red").timeline, [])
            self.assertEqual(tracker.view("blue").timeline[0].evidence[0].claim_id, outcome.claim_id)
            self.assertEqual(tracker.reviews(), [])

    async def test_same_blocker_words_are_not_identity_across_customers(self):
        with Tracker() as tracker:
            results = []
            for name in ("Acme", "Beta"):
                await tracker.register_entity(Entity(name, EntityKind.PROJECT, name))
                rec = SourceRecord("chat", name, "1", "2025-03-01", "Certificate missing")
                draft = ClaimDraft("SSO rollout", rec.text, rec.text, ClaimKind.BLOCKER,
                                   relationships=(Relationship(Role.CONCERNS_PROJECT, name),))
                results.append((await tracker.ingest(rec, claims=[draft])).claims[0])
                if name == "Acme":
                    vague = SourceRecord("mail", "unspecified", "1", "2025-03-02", rec.text)
                    pending, = (await tracker.ingest(vague, claims=[
                        ClaimDraft("SSO rollout", rec.text, rec.text, ClaimKind.BLOCKER)])).claims
                    self.assertEqual(pending.event_action, EventAction.UNCERTAIN)
                    self.assertNotEqual(pending.event_id, results[0].event_id)
            self.assertNotEqual(results[0].topic_id, results[1].topic_id)
            self.assertNotEqual(results[0].event_id, results[1].event_id)
            no_customer = SourceRecord("mail", "?", "1", "2025-03-03", "Certificate missing")
            unknown, = (await tracker.ingest(no_customer, claims=[
                ClaimDraft("SSO rollout", no_customer.text, no_customer.text, ClaimKind.BLOCKER)])).claims
            self.assertIsNotNone(unknown.review_id)
            self.assertEqual([x.event_id for x in tracker.entity_view("Acme").timeline], [results[0].event_id])

    async def test_local_adapters_use_on_disk_models_and_structured_output(self):
        with TemporaryDirectory() as models:
            gguf = Path(models, "model.gguf")
            gguf.touch()
            backend = Mock()
            backend.return_value.create_chat_completion.return_value = {"choices": [{"message": {"content": '{"claims":[]}'}}]}
            encoder = Mock()
            encoder.return_value.encode.return_value.tolist.return_value = [[1., 0.]]
            modules = {"llama_cpp": SimpleNamespace(Llama=backend),
                       "sentence_transformers": SimpleNamespace(SentenceTransformer=encoder)}
            with patch.dict("sys.modules", modules):
                embedder = SentenceTransformerEmbedder(models)
                self.assertEqual(embedder.embed(["text"]), [[1., 0.]])
                encoder.assert_called_once_with(models, local_files_only=True, trust_remote_code=False)
                with Tracker.with_llm(":memory:", LlamaCppLLM(gguf)) as tracker:
                    rec = SourceRecord("chat", "1", "1", "2025-01-01", "Thanks!")
                    result = await tracker.ingest(rec)
                    self.assertEqual((result.status, result.claims), ("processed", []))
            response_format = backend.return_value.create_chat_completion.call_args.kwargs["response_format"]
            self.assertIn("claims", response_format["schema"]["properties"])

import json
import sqlite3
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from threadtrail import ClaimDraft, Entity, Relationship, SourceRecord, Tracker
from threadtrail.models import Attribution, ClaimKind, EntityKind, EventAction, Modality, Role
from threadtrail.store import TrackerStore


class TrackerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tracker = Tracker()
        self.addCleanup(self.tracker.store.close)
        for entity in (
            Entity("acme", EntityKind.PROJECT, "Acme"),
            Entity("sso", EntityKind.SYSTEM, "Single sign-on", external_ids=("sys:123",)),
            Entity("rollout", EntityKind.OUTCOME, "Enable Acme SSO"),
            Entity("maya", EntityKind.PERSON, "Maya Lee", aliases=("Maya",)),
        ):
            await self.tracker.register_entity(entity)

    def record(self, source, item, day, text, revision=1):
        return SourceRecord.from_mapping(dict(source=source, item_id=item, revision=revision,
                                              timestamp=f"2025-03-{day:02}", text=text,
                                              link=f"https://{source}.example/{item}/{revision}"))

    async def add(self, item, text, *, day=3, edges=(), **kwargs):
        rec = self.record("jira", item, day, text)
        draft = ClaimDraft("Enable Acme SSO", text, text, relationships=tuple(edges), **kwargs)
        return (await self.tracker.ingest(rec, claims=[draft])).claims[0]

    async def test_acme_late_forward_replay_and_edit(self):
        common = (Relationship(Role.CONCERNS_OUTCOME, "rollout"), Relationship(Role.CONCERNS_PROJECT, "acme"),
                  Relationship(Role.AFFECTS_SYSTEM, "sys:123"))
        teams = self.record("teams", "t", 1, "Maya reports: Acme SSO is blocked pending a certificate.")
        mail = self.record("outlook", "o", 2, "----- Forwarded message -----\nLogin is on hold until credentials arrive.")
        jira = self.record("jira", "j", 4, "Acme received the certificate. SSO is unblocked.")
        blocked = ClaimDraft("Enable Acme SSO", "Waiting for certificate", teams.text, ClaimKind.BLOCKER,
                             event_key="acme:missing-cert", relationships=(*common, Relationship(Role.REPORTED_BY, "Maya")))
        resolved = ClaimDraft("Enable Acme SSO", "Certificate received", jira.text, ClaimKind.STATE_CHANGE,
                              relationships=common, resolves=("acme:missing-cert",))
        forwarded = replace(blocked, quote=mail.text.splitlines()[1], relationships=common)
        b = (await self.tracker.ingest(teams, claims=[blocked])).claims[0].event_id
        self.assertEqual([a.event_id for a in self.tracker.view("rollout").blockers], [b])
        r = (await self.tracker.ingest(jira, claims=[resolved])).claims[0].event_id
        before = self.tracker.view("rollout")
        self.assertEqual(before.blockers, [])
        self.assertEqual(before.current_state.event_id, r)
        copy = (await self.tracker.ingest(mail, claims=[forwarded])).claims[0]
        self.assertEqual((copy.event_id, copy.event_action), (b, EventAction.DUPLICATE))
        for entity, reason in (("rollout", Role.CONCERNS_OUTCOME), ("acme", Role.CONCERNS_PROJECT),
                               ("sso", Role.AFFECTS_SYSTEM)):
            view = self.tracker.entity_view(entity)
            self.assertEqual([a.event_id for a in view.timeline], [b, r])
            self.assertEqual({why.role for a in view.timeline for why in a.reasons}, {reason})
            state = view.groups["rollout"]
            self.assertEqual(state.blockers, [])
            self.assertEqual(state.last_meaningful_change.at, before.last_meaningful_change.at)
            self.assertEqual(state.current_state.evidence[0].link, jira.link)
            self.assertEqual({e.link for e in view.timeline[0].evidence}, {teams.link, mail.link})
            self.assertEqual(view.timeline[0].evidence[-1].attribution, Attribution.FORWARDED)
            self.assertEqual(view.timeline[0].confirmations, 1)
            self.assertIn(f"]({jira.link})", view.render_markdown())
        await self.tracker.save_view("Maya's reports", "maya", role=Role.REPORTED_BY)
        reports = self.tracker.saved_view("Maya's reports")
        self.assertEqual([a.event_id for a in reports.timeline], [b])
        self.assertEqual(reports.groups["rollout"].blockers, [])  # resolution exists outside this role filter
        self.assertEqual(self.tracker.entity_view("maya", role=Role.OWNS_PROJECT).timeline, [])
        self.assertEqual(self.tracker.entity_view("maya", role=Role.ASSIGNED_TO).timeline, [])
        for record in (teams, jira, mail):
            self.assertEqual((await self.tracker.ingest(record)).status, "skipped")
        self.assertEqual(len(self.tracker.store.active_events()), 2)

        edit = replace(teams, revision="3", text="Withdrawn.")
        await self.tracker.ingest(edit, claims=[])
        self.assertEqual(self.tracker.saved_view("Maya's reports").timeline, [])
        self.assertEqual([a.event_id for a in self.tracker.entity_view("acme").timeline], [b, r])
        self.assertEqual([e.link for e in self.tracker.view("rollout").timeline[0].evidence], [mail.link])
        self.assertEqual(self.tracker.view("rollout").blockers, [])
        self.assertEqual(self.tracker.search("pending"), [])
        self.assertEqual((await self.tracker.ingest(replace(teams, revision="2"))).status, "stale")

    async def test_entity_relationship_paths_have_evidence_and_effective_dates(self):
        await self.add("map", "Acme tracks the SSO rollout", edges=[
            Relationship(Role.TRACKS_OUTCOME, "rollout", subject="acme")])
        await self.add("owner", "Maya owns Acme from March 2 through March 4", edges=[
            Relationship(Role.OWNS_PROJECT, "acme", subject="maya", valid_from="2025-03-02", valid_to="2025-03-05")])
        outcome = [Relationship(Role.CONCERNS_OUTCOME, "rollout")]
        early = await self.add("early", "Design approved", day=1, edges=outcome, kind=ClaimKind.DECISION)
        event = await self.add("release", "Released", edges=outcome, kind=ClaimKind.MILESTONE)
        late = await self.add("late", "Revised design", day=5, edges=outcome, kind=ClaimKind.DECISION)
        project_ids = {a.event_id for a in self.tracker.entity_view("acme").timeline}
        self.assertTrue({early.event_id, event.event_id, late.event_id} <= project_ids)
        owner = self.tracker.entity_view("maya", role=Role.OWNS_PROJECT)
        by_id = {a.event_id: a for a in owner.timeline}
        self.assertNotIn(early.event_id, by_id)
        self.assertNotIn(late.event_id, by_id)
        why = by_id[event.event_id].reasons[0]
        self.assertEqual(why.via, ("rollout", "acme"))
        self.assertEqual([e.item_id for e in why.evidence], ["release", "map", "owner"])
        self.assertEqual(self.tracker.entity_view("maya", role=Role.REPORTED_BY).timeline, [])

    async def test_ambiguous_identity_role_correction_and_saved_rule_reopen(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tracker.sqlite"
            with TrackerStore(path) as store:
                tracker = Tracker(store)
                for id_ in ("p1", "p2"):
                    await tracker.register_entity(Entity(id_, EntityKind.PERSON, "Sam"))
                rec = self.record("teams", "sam", 3, "Sam reports the upgrade is ready")
                draft = ClaimDraft("Upgrade", "Ready", rec.text, relationships=(Relationship(Role.REPORTED_BY, "Sam"),))
                o = (await tracker.ingest(rec, claims=[draft])).claims[0]
                review, = tracker.reviews()
                self.assertEqual((review.stage, set(review.candidates)), ("entity", {"p1", "p2"}))
                await tracker.save_view("reports", "p2", role=Role.REPORTED_BY)
                self.assertEqual(tracker.saved_view("reports").timeline, [])
                await tracker.resolve_entity_review(review.id, "p2")
                why = tracker.saved_view("reports").timeline[0].reasons[0]
                self.assertEqual(why.evidence[0].claim_id, o.claim_id)
                await tracker.correct_role(why.relationship_ids[0], Role.ASSIGNED_TO)
            with TrackerStore(path) as store:
                tracker = Tracker(store)
                self.assertEqual(tracker.saved_view("reports").timeline, [])
                self.assertEqual([a.event_id for a in tracker.entity_view("p2", role=Role.ASSIGNED_TO).timeline],
                                 [o.event_id])
                self.assertEqual(store.corrections()[-1]["action"], "correct_role")
                self.assertEqual(tracker.reviews(), [])

    async def test_cross_outcome_exact_matching_and_grouping(self):
        await self.tracker.register_entity(Entity("audit", EntityKind.OUTCOME, "Audit compliance"))
        results = []
        for topic in ("rollout", "audit"):
            results.append(await self.add(topic, f"Approval for {topic}", event_key="approval:42",
                                          edges=[Relationship(Role.CONCERNS_OUTCOME, topic),
                                                 Relationship(Role.AFFECTS_SYSTEM, "sso")], kind=ClaimKind.DECISION))
        a, b = results
        self.assertEqual(a.event_id, b.event_id)
        self.assertEqual(self.tracker.view("audit").timeline[0].event_id, a.event_id)
        system = self.tracker.entity_view("sso")
        self.assertEqual(set(system.groups), {"rollout", "audit"})
        self.assertEqual([x.event_id for x in system.timeline], [a.event_id])
        split = await self.tracker.split_claim(b.claim_id)
        self.assertEqual(self.tracker.view("audit").timeline[0].event_id, split)
        await self.tracker.merge_events(a.event_id, split)
        self.assertEqual(self.tracker.view("audit").timeline[0].event_id, a.event_id)

    async def test_uncertain_events_conflicts_and_retracted_resolution(self):
        a = await self.add("blocked", "Production deployment is blocked", event_key="hold", kind=ClaimKind.BLOCKER)
        b = await self.add("maybe", "Deployment seems blocked", kind=ClaimKind.BLOCKER)
        self.assertNotEqual(a.event_id, b.event_id)
        self.assertEqual(b.event_action, EventAction.UNCERTAIN)
        await self.tracker.resolve_event_review(b.review_id, merge_into=a.event_id)
        release = await self.add("release", "Production is live", event_key="release", kind=ClaimKind.STATE_CHANGE,
                                 resolves=("hold",))
        await self.add("copy", "Rollout is complete", event_key="release", kind=ClaimKind.STATE_CHANGE)
        self.assertEqual(self.tracker.view(a.topic_id).blockers, [])
        # An independent duplicate still supports the release, but not the withdrawn resolution link.
        await self.tracker.ingest(self.record("jira", "release", 4, "Retracted", revision=2), claims=[])
        self.assertEqual([x.event_id for x in self.tracker.view(a.topic_id).blockers], [a.event_id])
        contrary = await self.add("conflict", "Not live in production", event_key="not-live",
                                  conflicts_with=("release",), kind=ClaimKind.STATE_CHANGE)
        view = self.tracker.view(a.topic_id)
        conflict, = view.conflicts
        self.assertEqual({conflict.a.event_id, conflict.b.event_id}, {release.event_id, contrary.event_id})
        await self.tracker.resolve_conflict(conflict.link_id, keep_event_id=release.event_id)
        self.assertNotIn(contrary.event_id, [x.event_id for x in self.tracker.view(a.topic_id).timeline])

    async def test_retries_are_atomic_and_quotes_are_literal(self):
        record = self.record("teams", "atomic", 2, "First fact. Second fact.")
        draft = ClaimDraft("One", "First fact", "First fact.")
        with self.assertRaisesRegex(ValueError, "claims="):
            await self.tracker.ingest(record)

        class FailJudge:
            async def decide(self, *args):
                raise RuntimeError("interrupted")

        retry = Tracker(self.tracker.store, event_judge=FailJudge())
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            await retry.ingest(record, claims=[draft, replace(draft, assertion="Second fact", quote="Second fact.")])
        self.assertFalse(retry.store.has_revision(*record.key))
        self.assertEqual(retry.search("First"), [])
        result = await self.tracker.ingest(record, claims=[draft, replace(draft, quote="FIRST FACT.")])
        self.assertEqual((len(result.claims), len(result.rejected)), (1, 1))
        self.assertEqual(self.tracker.search('First " OR (')[0].id, result.claims[0].event_id)

    async def test_enrichment_and_plans_do_not_advance_the_report_date(self):
        a = await self.add("qa", "Build 42 passed", day=1, kind=ClaimKind.MILESTONE, event_key="qa:42")
        b = await self.add("reviewer", "Kim signed off build 42", day=3, kind=ClaimKind.MILESTONE,
                           event_key="qa:42", detail="Reviewed by Kim")
        plan = await self.add("plan", "Build 42 will deploy", day=4, kind=ClaimKind.MILESTONE,
                              modality=Modality.PLANNED)
        self.assertEqual(b.event_action, EventAction.ENRICHMENT)
        view = self.tracker.view(a.topic_id)
        self.assertEqual(view.next_action.event_id, plan.event_id)
        self.assertEqual(view.last_meaningful_change.at, "2025-03-01T00:00:00+00:00")
        self.assertEqual([(e.item_id, e.detail) for e in view.current_state.evidence if e.detail],
                         [("reviewer", "Reviewed by Kim")])

    async def test_host_connection_rollback_and_ownership(self):
        conn = sqlite3.connect(":memory:")
        self.addCleanup(conn.close)
        conn.execute("CREATE TABLE host_data(n INTEGER)")
        conn.execute("INSERT INTO host_data VALUES(1)")
        with TrackerStore(conn) as store:
            tracker = Tracker(store)
            await tracker.ingest(self.record("jira", "j1", 1, "Chatter"), claims=[])
        self.assertTrue(conn.in_transaction)
        self.assertEqual(conn.execute("SELECT n FROM host_data").fetchone(), (1,))
        conn.rollback()
        self.assertEqual(conn.execute("SELECT count(*) FROM host_data").fetchone(), (0,))
        self.assertFalse(conn.execute("SELECT 1 FROM sqlite_master WHERE name='tt_records'").fetchone())


def scripted_llm(messages):
    """Stands in for a chat model: answers each pipeline stage from the prompt alone."""
    user = messages[-1]["content"]
    if "<record>" in user:
        text = user.split("<record>\n")[1].split("\n</record>")[0]
        blocked = "received" not in text
        claim = {"subject": "Enable Acme SSO", "assertion": "Waiting for certificate" if blocked else "Certificate received",
                 "quote": " ".join(text.split()).replace("'", "\u2019"), "kind": "blocker" if blocked else "state_change",
                 "modality": "reported", "relationships": [
                     {"role": "affects_system", "target": "SSO"}, {"role": "concerns_outcome", "target": "Acme rollout"},
                     *([{"role": "reported_by", "target": "Maya"}] if "Maya" in text else [])]}
        return f"Here you go:\n```json\n{json.dumps({'claims': [claim]})}\n```"
    if "<topics>" in user:
        if '"key": "T1"' in user:
            return {"action": "existing_topic", "topic": "T1", "reason": "same outcome"}
        return {"action": "new_topic", "title": "Enable Acme SSO", "reason": "first mention"}
    if '"assertion": "Certificate received"' in user.split("<events>")[0]:
        return {"action": "new_event", "resolves": ["E1"], "reason": "unblocks"}
    return {"action": "duplicate", "event": "E1", "reason": "same blocker"}


class PlainTextTests(unittest.IsolatedAsyncioTestCase):
    async def test_text_and_a_model_are_all_a_caller_supplies(self):
        with Tracker(llm=scripted_llm, embedder=lambda texts: [[1.0, 0.0] for _ in texts]) as tracker:
            report = "Maya reports:\nAcme SSO is blocked, it's pending a certificate."
            first = await tracker.ingest(report, source="teams", timestamp="2025-03-01", link="https://teams.example/1")
            copy = await tracker.ingest("FYI Acme SSO is blocked pending a certificate.", source="outlook",
                                        timestamp="2025-03-02")
            await tracker.ingest("Acme received the certificate.", source="jira", timestamp="2025-03-04")
            self.assertEqual(first.rejected, [])
            blocker = first.claims[0].event_id
            self.assertEqual((copy.claims[0].event_id, copy.claims[0].event_action), (blocker, "duplicate"))
            self.assertEqual((await tracker.ingest(report, source="teams")).status, "skipped")

            topic, = tracker.topics()
            view = tracker.view("Enable Acme SSO")
            self.assertEqual((view.topic.id, view.blockers, len(view.timeline)), (topic.id, [], 2))
            self.assertEqual(view.current_state.text, "Certificate received")
            evidence = view.timeline[0].evidence[0]
            self.assertEqual((evidence.quote, evidence.link), (report, "https://teams.example/1"))
            # Names met in the text need no registration, and an unknown outcome name is routed, not parked.
            self.assertEqual(len(tracker.entity_view("sso").timeline), 2)
            self.assertEqual([a.event_id for a in tracker.entity_view("Maya", role="reported_by").timeline], [blocker])
            self.assertEqual(tracker.reviews(), [])

    async def test_prose_without_a_model_and_misplaced_details_are_refused(self):
        with Tracker() as tracker:
            with self.assertRaisesRegex(ValueError, "llm="):
                await tracker.ingest("Deployed.")
            with self.assertRaises(TypeError):
                await tracker.ingest(SourceRecord("mail", "1", "1", "2025-01-01", "Deployed."), source="chat", claims=[])
            await tracker.register_entity("pay", "system", "Payments", aliases=["billing"])
            await tracker.register_entity("billing", "person", "Billing Bot")
            result = await tracker.ingest("Deployed.", claims=[ClaimDraft(
                "Release", "Deployed", "Deployed.", "milestone", relationships=[("affects_system", "billing")])])
            self.assertEqual(tracker.entity_view("pay").timeline[0].event_id, result.claims[0].event_id)

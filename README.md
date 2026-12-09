# threadtrail

# Implementation Plan: Cross-Source Topic & Progress Tracker

**Suggested filename:** `plans.md`

## Goal and scope

Turn normalized Outlook, Teams, Jira, and similar records into a progress view organized by **outcome**, not by source or thread. A user should be able to open a topic such as “Ship SSO for Acme” and see what changed, what is blocked, what happens next, and which records support those statements.

**Input assumption:** Each record includes its text, source, stable item ID, revision, timestamp, and source link. Thread IDs and ticket references are optional. Connectors and ingestion are out of scope.

**Key design decision:** Topic assignment and deduplication are separate decisions. First ask, “Which outcome does this claim update?” Then ask, “What does it add to what we already know?”

## Data model

| Entity | Purpose | Key fields |
|---|---|---|
| Source revision | Identify a specific version of an input | Source, item ID, revision, recorded time, thread ID, link |
| Claim | Capture one assertion from that revision | Subject, assertion, scope, effective time if known, certainty, supporting quote |
| Topic | Define an independently trackable outcome | Title, scope, aliases, ticket references |
| Event | Represent a milestone, blocker, decision, or state change within a topic | Topic ID, assertion, scope, effective time, supporting claim IDs |
| Review item | Preserve a decision that cannot safely be automated | Claim ID, candidate topics or events, reason, resolution |

## Implementation milestones

### 1. Establish replay-safe storage and a test set

- [ ] Store source revisions under a unique `(source, item_id, revision)` key. Process each revision transactionally so a retry after partial failure cannot double-count events.
- [ ] Create a labeled fixture set covering cross-source paraphrases, multi-topic messages, edited records, quoted updates, and changes of state.
- [ ] Label expected **topic assignment** separately from expected **event relationship** so failures can be diagnosed independently.

### 2. Extract atomic claims

- [ ] Use an LLM with a structured output schema to split each record into independently trackable claims. Allow zero claims for acknowledgments or unrelated chatter.
- [ ] Require an exact supporting quote for each claim and validate it against the input. Leave unknown fields unset.
- [ ] Distinguish plans from reported outcomes. Store effective time separately from message time; a forwarded email may describe an older event.

**Acceptance example:** “QA passed, but rollout is waiting on Acme’s certificate” produces a milestone and a blocker. It does not produce a deployment event.

### 3. Assign each claim to a topic

- [ ] Retrieve candidates using the union of exact ticket or alias matches, semantic search over topic descriptions, and prior thread associations.
- [ ] Ask the LLM which candidate outcome the claim **directly updates**. Return `existing_topic`, `new_topic`, or `ambiguous`, with a short reason.
- [ ] Route claims individually rather than assigning the entire message to one topic. Queue ambiguous matches for review instead of forcing the nearest match.

**Acceptance example:** A Teams post reporting progress on Acme SSO and asking about an unrelated billing migration does not merge the two topics.

### 4. Reconcile claims against topic events

Use similarity to retrieve candidate events, then compare their subject, scope, effective time, and certainty before changing stored state.

| Decision | Action |
|---|---|
| `duplicate` | Attach the new source evidence to the existing event. Do not advance the last meaningful change. |
| `enrichment` | Add only the new detail and link it to the claim that supports it. |
| `new_event` | Append a distinct milestone or state change. Preserve prior events. |
| `conflict` | Retain both assertions and flag the disagreement unless scope or timing resolves it. |

- [ ] Treat a forwarded or quoted copy as additional provenance, not independent confirmation.
- [ ] When an edited source removes or corrects a claim, mark the old evidence as superseded and recompute affected events. Preserve the revision history.

**Acceptance example:** “Build 42 passed QA” in Jira and “QA signed off on build 42” in Teams produce one event with two links. “Build 42 deployed to staging” produces a second event.

### 5. Generate and evaluate the progress view

- [ ] Derive **current state, last meaningful change, blockers, next action, and unresolved conflicts** from stored events. Link each displayed assertion to its evidence; show “unknown” rather than inventing a next action.
- [ ] Order changes by effective time when known. An old email imported today must not overwrite a newer confirmed state solely because it was processed last.
- [ ] Support reviewer corrections for topic assignment, false merges, and missed duplicates. Rebuild affected views from corrected events rather than patching summary text.
- [ ] Evaluate topic routing accuracy, false event merges, missed duplicates, and review volume separately. Prioritize preventing false merges: two visible copies are easier to correct than a silently lost milestone.

## MVP definition of done

Run a fixed set of normalized records through the pipeline, inspect the resulting topic views, then replay the same records in a different arrival order. The fixture passes when distinct outcomes remain separate, paraphrases share one event, genuine state changes remain visible, and every displayed progress assertion traces back to a source quote. Replaying records must not create new events or change a topic’s status.
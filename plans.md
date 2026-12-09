# ThreadTrail — Implementation Plan

**Goal:** Turn scattered updates from Outlook, Teams, Jira, and other sources into a local, searchable record of what happened. Let users follow the same work by outcome, project, system, or person without copying events between threads.

**Core design:** Store an event once; show it in every relevant thread. A thread is a **view over events and their relationships**, not a container an update must belong to. An embedding helps find possible connections; it is not the authoritative representation of a thread.

## 1. Scope and architecture

**Input:** The text of an update. `source`, `item_id`, `revision`, `timestamp`, and a source link are optional details; when absent, the text identifies the item and the report time is now. Thread IDs, ticket references, authors, and links to quoted records are further optional context. Building connectors is out of scope.

**Calling API:** One object and one write method: `Tracker(db, llm=..., embedder=...)`, then `await tracker.ingest(text)`. The caller supplies whatever it has for a model (a function, a client, or a local model path) and never assembles pipeline stages or registers entities first. Reads take an ID or a name. Enums are accepted as plain strings. Structured claims and replaceable stages remain available but are not required knowledge.

**MVP stack:**

- **SQLite** stores records, claims, entities, relationships, events, and review decisions. Use full-text search for an initial retrieval baseline.
- **A pretrained embedding model** adds semantic retrieval when identifiers and wording differ. Generating embeddings is inference, not training; the index can be rebuilt without changing stored facts.
- **An optional local LLM** extracts claims from prose and compares ambiguous candidates. The pipeline should also accept structured claims directly so storage, deduplication, and views can be tested without a model.

No model training or external inference service is required.

## 2. Data model

| Object | Purpose |
|---|---|
| **Source revision** | Immutable version of an input, keyed by `(source, item_id, revision)`. Retain its text, timestamp, and link. |
| **Claim** | One assertion from one revision, with an exact supporting quote, scope, effective time if known, and modality such as *planned* or *reported complete*. |
| **Entity** | A project, system, person, or outcome with a stable ID, aliases, and optional external identifiers. Model an outcome explicitly when it has its own progress, such as “Enable SSO for Acme.” |
| **Relationship** | A typed link such as `event affects system`, `event concerns project`, or `person owns project`. Record the evidence for the link; preserve effective dates when relevant. |
| **Event** | A distinct milestone, blocker, decision, or state change supported by one or more claims. Keep evidence attached to the specific details it supports. |
| **Thread view** | A saved query over events and relationships. It stores the selection rule, not copies of matching events. |
| **Review decision** | A recorded resolution for ambiguous identities, event matches, or conflicting assertions. |

**Important distinction:** “Maya reported a blocker,” “Maya is assigned to resolve it,” and “Maya owns the project” are different relationships. A person view should say *why* an event appears rather than treating every mention as ownership.

## 3. Processing pipeline

| Step | Implementation |
|---|---|
| **1. Ingest** | Skip a revision already processed successfully. Commit its claims, event updates, and processing status together so retries are safe. |
| **2. Extract** | Split the record into independently trackable claims. Allow zero claims for chatter. Validate supporting quotes against the input, tolerating only whitespace and typographic differences and storing the verbatim span. Preserve uncertainty, and distinguish when something happened from when it was reported. |
| **3. Resolve entities** | Match stable IDs first, then aliases and contextual evidence. A claim may link to several entities. Register a person, system, or project named for the first time; hand an unknown outcome name to routing. Leave ambiguous links unresolved rather than merging two people or projects because their names are similar. |
| **4. Retrieve event candidates** | Combine exact references, entity links, text search, and optional embedding similarity. Source-thread membership is a hint, not a boundary: a duplicate may arrive through another project or person view. |
| **5. Reconcile** | Compare the claim with candidate events using subject, action, scope, time, and modality. Apply the decision rules below. Do not merge on a similarity score alone. |
| **6. Refresh views** | Recompute affected views from events and supported relationships. On source edits, supersede the old evidence and reassess affected facts; do not remove an event still supported by another source. |

### Event reconciliation rules

| Decision | Example | Result |
|---|---|---|
| **Duplicate** | “Build 42 passed QA” and “QA signed off on build 42” | One event, two evidence links. No change to the progress date. |
| **Enrichment** | A follow-up names the reviewer for that sign-off | Add the reviewer with its own evidence; do not create another sign-off. |
| **New event** | “Build 42 deployed to staging” after QA sign-off | Append the deployment. Preserve the QA milestone. |
| **Conflict** | Two reports disagree about whether the same deployment reached production | Check scope and effective time. If still incompatible, retain both assertions and surface the disagreement. |
| **Uncertain match** | Two certificate blockers sound alike, but the customer is unidentified in one | Keep them separate pending review. |

## 4. Thread and progress views

Start with four useful queries:

| View | Selection rule |
|---|---|
| **Outcome** | Events advancing or blocking a particular outcome |
| **Project** | Events explicitly linked to the project or to its tracked outcomes |
| **System** | Events affecting the system, across projects |
| **Person** | Events filtered by a selected role: reported by, assigned to, or associated through project ownership |

Show a timeline and, where supported, **current state, last meaningful change, open blockers, and next action**. For broad person or system views, group progress by outcome rather than inventing a single overall status. Link each summary assertion to evidence. A newly imported copy of an old update must not make the work appear to have advanced today.

## 5. Delivery milestones

- [x] **M1 — Prove the data model.** Load hand-authored events into SQLite. Demonstrate that one blocker appears in project, system, and person views under the same event ID, with the correct role in each.
- [x] **M2 — Add ingestion and exact matching.** Support revision-safe processing, source links, explicit entity IDs, and structured claims. Test retries and edits before introducing fuzzy matching.
- [ ] **M3 — Add prose extraction and semantic retrieval.** Run pretrained models locally. Use a labeled fixture set to check whether embeddings find paraphrases missed by text search and whether LLM comparison incorrectly merges distinct events.
- [x] **M4 — Add progress and review.** Surface unresolved matches and conflicts. Allow a reviewer to split a false merge, merge duplicates, or correct a role, then rebuild affected views from the corrected records.

**Implementation evidence:** `tests/test_tracker.py` covers M1, M2, M4 and the acceptance scenario below. `PlainTextTests` covers the text-only calling API with a scripted model. `tests/test_install.py` installs a downstream wheel with a declared ThreadTrail dependency. For M3, local inference adapters, a labeled fixture, and a comparison runner are implemented (`threadtrail/local.py`, `threadtrail/benchmark.py`, `tests/test_retrieval.py`). Measuring actual pretrained embedding recall and LLM false merges remains open until the benchmark is run with chosen model weights; neither the fixture oracle nor a hashing embedder establishes model quality.

## 6. MVP acceptance test

Use one scenario end to end:

1. **Teams:** Maya reports that the Acme SSO rollout is blocked pending a certificate.
2. **Outlook:** A colleague forwards the same update using different wording.
3. **Jira:** A later update confirms that the certificate was received and the blocker is resolved.

**Pass criteria:** Teams and Outlook support one blocker event. Jira contributes a distinct resolution event rather than overwriting the blocker. The Acme project view and SSO system view show the same two-event history. Maya’s *reported by* view shows her report, but the system does not infer that she owns the rollout. Importing the older email last does not reopen the blocker, and replaying all three records creates no new events. Every displayed progress claim links back to its source.

"""SQLite persistence; all ThreadTrail tables can coexist in a host database."""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .models import (
    SUPPORT_ROLES,
    ENDPOINTS,
    Attribution,
    Certainty,
    Claim,
    ClaimDraft,
    ClaimKind,
    Entity,
    EntityKind,
    Event,
    EventLink,
    Evidence,
    EvidenceRole,
    Modality,
    Relationship,
    ReviewItem,
    Role,
    SourceRecord,
    SupportedRelationship,
    Topic,
    revision_rank,
)
from .text import pack_vector, unpack_vector

SCHEMA = """
CREATE TABLE IF NOT EXISTS tt_records (
  id            TEXT PRIMARY KEY,
  source        TEXT NOT NULL,
  item_id       TEXT NOT NULL,
  revision      TEXT NOT NULL,
  revision_rank TEXT NOT NULL,
  recorded_at   TEXT NOT NULL,
  thread_id     TEXT,
  link          TEXT,
  text          TEXT NOT NULL,
  ticket_refs   TEXT NOT NULL DEFAULT '[]',
  labels        TEXT NOT NULL DEFAULT '[]',
  metadata      TEXT NOT NULL DEFAULT '{}',
  state         TEXT NOT NULL,             -- current | superseded
  extracted     INTEGER NOT NULL DEFAULT 0,
  processed_at  TEXT NOT NULL,
  UNIQUE(source, item_id, revision)
);
CREATE INDEX IF NOT EXISTS tt_records_item ON tt_records(source, item_id);

CREATE TABLE IF NOT EXISTS tt_topics (
  id          TEXT PRIMARY KEY,
  title       TEXT NOT NULL,
  scope       TEXT,
  aliases     TEXT NOT NULL DEFAULT '[]',
  ticket_refs TEXT NOT NULL DEFAULT '[]',
  embedding   BLOB,
  created_at  TEXT NOT NULL,
  merged_into TEXT
);

CREATE TABLE IF NOT EXISTS tt_topic_labels (
  topic_id TEXT NOT NULL REFERENCES tt_topics(id),
  label    TEXT NOT NULL,
  PRIMARY KEY (topic_id, label)
);

CREATE TABLE IF NOT EXISTS tt_claims (
  id           TEXT PRIMARY KEY,
  record_id    TEXT NOT NULL REFERENCES tt_records(id),
  ordinal      INTEGER NOT NULL,
  subject      TEXT NOT NULL,
  assertion    TEXT NOT NULL,
  quote        TEXT NOT NULL,
  kind         TEXT NOT NULL,
  modality     TEXT NOT NULL,
  scope        TEXT,
  effective_at TEXT,
  certainty    TEXT NOT NULL,
  attribution  TEXT NOT NULL,
  detail       TEXT,
  ticket_refs  TEXT NOT NULL DEFAULT '[]',
  labels       TEXT NOT NULL DEFAULT '[]',
  extra        TEXT NOT NULL DEFAULT '{}',
  embedding    BLOB,
  topic_id     TEXT REFERENCES tt_topics(id),
  route_status TEXT NOT NULL DEFAULT 'pending',
  superseded   INTEGER NOT NULL DEFAULT 0,
  created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS tt_claims_topic ON tt_claims(topic_id);
CREATE INDEX IF NOT EXISTS tt_claims_record ON tt_claims(record_id);

CREATE TABLE IF NOT EXISTS tt_events (
  id           TEXT PRIMARY KEY,
  topic_id     TEXT NOT NULL REFERENCES tt_topics(id),
  kind         TEXT NOT NULL,
  modality     TEXT NOT NULL,
  subject      TEXT NOT NULL,
  assertion    TEXT NOT NULL,
  scope        TEXT,
  certainty    TEXT NOT NULL,
  effective_at TEXT,
  sort_at      TEXT NOT NULL,
  active       INTEGER NOT NULL DEFAULT 1,
  dismissed    INTEGER NOT NULL DEFAULT 0,
  merged_into  TEXT,
  created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS tt_events_topic ON tt_events(topic_id, active);

CREATE TABLE IF NOT EXISTS tt_evidence (
  event_id   TEXT NOT NULL REFERENCES tt_events(id),
  claim_id   TEXT NOT NULL UNIQUE REFERENCES tt_claims(id),
  role       TEXT NOT NULL,
  detail     TEXT,
  created_at TEXT NOT NULL,
  PRIMARY KEY (event_id, claim_id)
);

CREATE TABLE IF NOT EXISTS tt_links (
  id         TEXT PRIMARY KEY,
  from_event TEXT NOT NULL REFERENCES tt_events(id),
  to_event   TEXT NOT NULL REFERENCES tt_events(id),
  relation   TEXT NOT NULL,               -- resolves | conflicts_with
  resolved   INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  UNIQUE(from_event, to_event, relation)
);

CREATE TABLE IF NOT EXISTS tt_reviews (
  id          TEXT PRIMARY KEY,
  claim_id    TEXT NOT NULL REFERENCES tt_claims(id),
  stage       TEXT NOT NULL,
  candidates  TEXT NOT NULL DEFAULT '[]',
  reason      TEXT NOT NULL DEFAULT '',
  status      TEXT NOT NULL DEFAULT 'open',
  resolution  TEXT NOT NULL DEFAULT '{}',
  created_at  TEXT NOT NULL,
  resolved_at TEXT
);

CREATE TABLE IF NOT EXISTS tt_corrections (
  id         TEXT PRIMARY KEY,
  action     TEXT NOT NULL,
  payload    TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tt_entities (
  id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL,
  aliases TEXT NOT NULL DEFAULT '[]', external_ids TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS tt_relationships (
  id TEXT PRIMARY KEY, claim_id TEXT NOT NULL REFERENCES tt_claims(id), role TEXT NOT NULL,
  subject_ref TEXT, target_ref TEXT NOT NULL,
  subject_id TEXT REFERENCES tt_entities(id), target_id TEXT REFERENCES tt_entities(id),
  subject_review TEXT REFERENCES tt_reviews(id), target_review TEXT REFERENCES tt_reviews(id),
  valid_from TEXT, valid_to TEXT
);
CREATE INDEX IF NOT EXISTS tt_relationship_claim ON tt_relationships(claim_id);
CREATE INDEX IF NOT EXISTS tt_relationship_target ON tt_relationships(target_id, role);
CREATE TABLE IF NOT EXISTS tt_saved_views (
  name TEXT PRIMARY KEY, entity_id TEXT NOT NULL REFERENCES tt_entities(id), role TEXT
);
CREATE TABLE IF NOT EXISTS tt_event_refs (
  claim_id TEXT NOT NULL REFERENCES tt_claims(id), relation TEXT NOT NULL, ref TEXT NOT NULL,
  PRIMARY KEY (claim_id, relation, ref)
);
CREATE INDEX IF NOT EXISTS tt_event_ref_lookup ON tt_event_refs(ref, relation);
CREATE TABLE IF NOT EXISTS tt_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS tt_link_support (
  link_id TEXT NOT NULL REFERENCES tt_links(id) ON DELETE CASCADE,
  from_claim TEXT NOT NULL REFERENCES tt_claims(id), to_claim TEXT NOT NULL REFERENCES tt_claims(id),
  PRIMARY KEY (link_id, from_claim, to_claim)
);

CREATE VIRTUAL TABLE IF NOT EXISTS tt_claim_fts USING fts5(
  subject, assertion, quote, scope, content='tt_claims', content_rowid='rowid'
);
CREATE TRIGGER IF NOT EXISTS tt_claim_index AFTER INSERT ON tt_claims BEGIN
  INSERT INTO tt_claim_fts(rowid, subject, assertion, quote, scope)
  VALUES (new.rowid, new.subject, new.assertion, new.quote, new.scope);
END;
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _new_id() -> str:
    return uuid.uuid4().hex


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _loads(value: str | None, default: Any) -> Any:
    return json.loads(value) if value else default


class TrackerStore:
    """Thin repository over SQLite. Single-writer; the `Tracker` serializes mutations."""

    def __init__(self, path_or_conn: str | Path | sqlite3.Connection = ":memory:") -> None:
        self._owns_connection = not isinstance(path_or_conn, sqlite3.Connection)
        if isinstance(path_or_conn, sqlite3.Connection):
            self.conn = path_or_conn
        else:
            if str(path_or_conn) != ":memory:":
                Path(path_or_conn).parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(str(path_or_conn), isolation_level=None, check_same_thread=False)
            self.conn.row_factory = sqlite3.Row
            self._execute("PRAGMA journal_mode=WAL;")
            self._execute("PRAGMA foreign_keys=ON;")
        # executescript would implicitly commit a transaction belonging to the caller.
        with self.transaction():
            has_fts = self._execute("SELECT 1 FROM sqlite_master WHERE name='tt_claim_fts'").fetchone()
            statement = ""
            for line in SCHEMA.splitlines(keepends=True):
                statement += line
                if sqlite3.complete_statement(statement):
                    self._execute(statement)
                    statement = ""
            if not has_fts:
                self._execute("INSERT INTO tt_claim_fts(tt_claim_fts) VALUES('rebuild')")
            self._execute("""INSERT OR IGNORE INTO tt_entities(id, kind, name, aliases)
                             SELECT id, 'outcome', title, aliases FROM tt_topics""")
            for table in ("tt_claims", "tt_topics"):  # databases written before vectors were packed
                for row in self._execute(f"SELECT id, embedding FROM {table} WHERE typeof(embedding)='text'").fetchall():
                    self._execute(f"UPDATE {table} SET embedding=? WHERE id=?",
                                  (pack_vector(json.loads(row["embedding"])), row["id"]))

    def _execute(self, sql: str, args: Iterable[Any] = ()) -> sqlite3.Cursor:
        cursor = self.conn.cursor()
        cursor.row_factory = sqlite3.Row
        return cursor.execute(sql, tuple(args))

    def __enter__(self) -> TrackerStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ transactions
    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Atomic unit of work (SAVEPOINT so it nests inside a host transaction)."""
        name = f"tt_{uuid.uuid4().hex[:8]}"
        self._execute(f"SAVEPOINT {name}")
        try:
            yield
        except BaseException:
            self._execute(f"ROLLBACK TO {name}")
            self._execute(f"RELEASE {name}")
            raise
        else:
            self._execute(f"RELEASE {name}")

    def close(self) -> None:
        if self._owns_connection:
            self.conn.close()

    # ------------------------------------------------------------------ records
    def has_revision(self, source: str, item_id: str, revision: str) -> bool:
        row = self._execute(
            "SELECT 1 FROM tt_records WHERE source=? AND item_id=? AND revision=?", (source, item_id, str(revision))
        ).fetchone()
        return row is not None

    def max_revision_rank(self, source: str, item_id: str) -> str | None:
        row = self._execute(
            "SELECT MAX(revision_rank) AS r FROM tt_records WHERE source=? AND item_id=?", (source, item_id)
        ).fetchone()
        return row["r"] if row else None

    def insert_record(self, record: SourceRecord, *, state: str, extracted: bool) -> str:
        rid = _new_id()
        self._execute(
            """INSERT INTO tt_records(id, source, item_id, revision, revision_rank, recorded_at, thread_id, link, text,
                                      ticket_refs, labels, metadata, state, extracted, processed_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                rid,
                record.source,
                record.item_id,
                record.revision,
                revision_rank(record.revision),
                record.recorded_at,
                record.thread_id,
                record.link,
                record.text,
                _dumps(list(record.ticket_refs)),
                _dumps(list(record.labels)),
                _dumps(record.metadata),
                state,
                1 if extracted else 0,
                _now(),
            ),
        )
        return rid

    def record_text(self, record_id: str) -> str:
        row = self._execute("SELECT text FROM tt_records WHERE id=?", (record_id,)).fetchone()
        return row["text"] if row else ""

    def supersede_older_revisions(self, source: str, item_id: str, rank: str) -> tuple[int, set[str]]:
        """Mark older revisions and their claims superseded. Returns (claim count, affected event ids)."""
        self._execute(
            "UPDATE tt_records SET state='superseded' WHERE source=? AND item_id=? AND revision_rank < ?",
            (source, item_id, rank),
        )
        rows = self._execute(
            """SELECT c.id FROM tt_claims c JOIN tt_records r ON r.id=c.record_id
               WHERE r.source=? AND r.item_id=? AND r.revision_rank < ? AND c.superseded=0""",
            (source, item_id, rank),
        ).fetchall()
        claim_ids = [r["id"] for r in rows]
        events: set[str] = set()
        for cid in claim_ids:
            self._execute("UPDATE tt_claims SET superseded=1 WHERE id=?", (cid,))
            self._execute(
                "UPDATE tt_reviews SET status='obsolete', resolved_at=? WHERE claim_id=? AND status='open'", (_now(), cid)
            )
            ev = self.event_id_for_claim(cid)
            if ev:
                events.add(ev)
        return len(claim_ids), events

    # ------------------------------------------------------------------ claims
    def insert_claim(
        self, record_id: str, record: SourceRecord, ordinal: int, draft: ClaimDraft, embedding: list[float] | None
    ) -> Claim:
        cid = _new_id()
        self._execute(
            """INSERT INTO tt_claims(id, record_id, ordinal, subject, assertion, quote, kind, modality, scope, effective_at,
                                     certainty, attribution, detail, ticket_refs, labels, extra, embedding, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                cid,
                record_id,
                ordinal,
                draft.subject,
                draft.assertion,
                draft.quote,
                str(draft.kind),
                str(draft.modality),
                draft.scope,
                draft.effective_at,
                str(draft.certainty),
                str(draft.attribution),
                draft.detail,
                _dumps(list(draft.ticket_refs)),
                _dumps(list(draft.labels)),
                _dumps(draft.extra),
                pack_vector(embedding),
                _now(),
            ),
        )
        refs = [("key", draft.event_key)] if draft.event_key else []
        refs.extend(("resolves", ref) for ref in draft.resolves)
        refs.extend(("conflicts_with", ref) for ref in draft.conflicts_with)
        for relation, ref in set(refs):
            self._execute("INSERT INTO tt_event_refs VALUES(?,?,?)", (cid, relation, ref))
        claim = self.get_claim(cid)
        assert claim is not None
        return claim

    _CLAIM_SELECT = """
        SELECT c.*, r.source, r.item_id, r.revision, r.revision_rank, r.recorded_at, r.thread_id, r.link,
               (SELECT ref FROM tt_event_refs WHERE claim_id=c.id AND relation='key') AS event_key
        FROM tt_claims c JOIN tt_records r ON r.id = c.record_id
    """

    @staticmethod
    def _row_to_claim(row: sqlite3.Row) -> Claim:
        return Claim(
            id=row["id"],
            record_id=row["record_id"],
            ordinal=row["ordinal"],
            source=row["source"],
            item_id=row["item_id"],
            revision=row["revision"],
            recorded_at=row["recorded_at"],
            thread_id=row["thread_id"],
            link=row["link"],
            subject=row["subject"],
            assertion=row["assertion"],
            quote=row["quote"],
            kind=ClaimKind(row["kind"]),
            modality=Modality(row["modality"]),
            scope=row["scope"],
            effective_at=row["effective_at"],
            certainty=Certainty(row["certainty"]),
            attribution=Attribution(row["attribution"]),
            detail=row["detail"],
            ticket_refs=tuple(_loads(row["ticket_refs"], [])),
            labels=tuple(_loads(row["labels"], [])),
            extra=_loads(row["extra"], {}),
            topic_id=row["topic_id"],
            route_status=row["route_status"],
            superseded=bool(row["superseded"]),
            embedding=unpack_vector(row["embedding"]),
            event_key=row["event_key"],
        )

    def get_claim(self, claim_id: str) -> Claim | None:
        row = self._execute(self._CLAIM_SELECT + " WHERE c.id=?", (claim_id,)).fetchone()
        return self._row_to_claim(row) if row else None

    def set_embedding(self, kind: str, row_id: str, vector: list[float] | None) -> None:
        table = {"claim": "tt_claims", "topic": "tt_topics"}[kind]
        self._execute(f"UPDATE {table} SET embedding=? WHERE id=?", (pack_vector(vector), row_id))

    def get_meta(self, key: str) -> str | None:
        row = self._execute("SELECT value FROM tt_meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else None

    def set_meta(self, key: str, value: str | None) -> None:
        if value is None:
            self._execute("DELETE FROM tt_meta WHERE key=?", (key,))
        else:
            self._execute("INSERT INTO tt_meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                          (key, value))

    def claims(self, *, active_only: bool = True) -> list[Claim]:
        where = " WHERE c.superseded=0" if active_only else ""
        rows = self._execute(self._CLAIM_SELECT + where + " ORDER BY r.recorded_at, c.ordinal").fetchall()
        return [self._row_to_claim(r) for r in rows]

    def claims_for_event(self, event_id: str) -> list[Claim]:
        rows = self._execute(
            self._CLAIM_SELECT + " JOIN tt_evidence ev ON ev.claim_id=c.id WHERE ev.event_id=?", (event_id,)
        ).fetchall()
        return [self._row_to_claim(r) for r in rows]

    def set_claim_topic(self, claim_id: str, topic_id: str | None, route_status: str) -> None:
        self._execute(
            "UPDATE tt_claims SET topic_id=?, route_status=? WHERE id=?", (topic_id, route_status, claim_id)
        )

    def topic_ids_for_thread(self, thread_id: str, *, exclude_claim: str | None = None) -> list[str]:
        rows = self._execute(
            """SELECT DISTINCT c.topic_id FROM tt_claims c JOIN tt_records r ON r.id=c.record_id
               WHERE r.thread_id=? AND c.topic_id IS NOT NULL AND c.superseded=0 AND c.id != ?""",
            (thread_id, exclude_claim or ""),
        ).fetchall()
        return [self.resolve_topic_id(r["topic_id"]) for r in rows]

    def topic_ids_for_item(self, source: str, item_id: str) -> list[str]:
        rows = self._execute(
            """SELECT DISTINCT c.topic_id FROM tt_claims c JOIN tt_records r ON r.id=c.record_id
               WHERE r.source=? AND r.item_id=? AND c.topic_id IS NOT NULL AND c.superseded=0""",
            (source, item_id),
        ).fetchall()
        return [self.resolve_topic_id(r["topic_id"]) for r in rows]

    def routed_claim_vectors(self) -> list[tuple[str, bytes]]:
        """(topic_id, packed vector) per active routed claim; resolve merged topic IDs after ranking."""
        return [tuple(r) for r in self._execute(
            """SELECT c.topic_id, c.embedding FROM tt_claims c
               WHERE c.topic_id IS NOT NULL AND c.superseded=0 AND c.embedding IS NOT NULL"""
        )]

    # ------------------------------------------------------------------ topics
    def insert_topic(
        self,
        title: str,
        scope: str | None,
        aliases: Iterable[str],
        ticket_refs: Iterable[str],
        embedding: list[float] | None,
        *,
        topic_id: str | None = None,
    ) -> str:
        tid = topic_id or _new_id()
        aliases = sorted(set(aliases))
        self._execute(
            "INSERT INTO tt_topics(id, title, scope, aliases, ticket_refs, embedding, created_at) VALUES (?,?,?,?,?,?,?)",
            (
                tid,
                title,
                scope,
                _dumps(sorted(set(aliases))),
                _dumps(sorted(set(ticket_refs))),
                pack_vector(embedding),
                _now(),
            ),
        )
        self._execute("INSERT OR IGNORE INTO tt_entities(id,kind,name,aliases) VALUES(?,'outcome',?,?)",
                      (tid, title, _dumps(aliases)))
        return tid

    def update_topic(
        self,
        topic_id: str,
        *,
        aliases: Iterable[str] | None = None,
        ticket_refs: Iterable[str] | None = None,
        embedding: list[float] | None = None,
        title: str | None = None,
        scope: str | None = None,
    ) -> None:
        sets: list[str] = []
        args: list[Any] = []
        for col, val in (
            ("aliases", None if aliases is None else _dumps(sorted(set(aliases)))),
            ("ticket_refs", None if ticket_refs is None else _dumps(sorted(set(ticket_refs)))),
            ("embedding", pack_vector(embedding)),
            ("title", title),
            ("scope", scope),
        ):
            if val is not None:
                sets.append(f"{col}=?")
                args.append(val)
        if sets:
            self._execute(f"UPDATE tt_topics SET {', '.join(sets)} WHERE id=?", (*args, topic_id))
            self._execute("""UPDATE tt_entities SET (name, aliases) =
                             (SELECT title, aliases FROM tt_topics WHERE id=?) WHERE id=?""", (topic_id, topic_id))

    def resolve_topic_id(self, topic_id: str) -> str:
        seen = set()
        current = topic_id
        while current not in seen:
            seen.add(current)
            row = self._execute("SELECT merged_into FROM tt_topics WHERE id=?", (current,)).fetchone()
            if not row or not row["merged_into"]:
                return current
            current = row["merged_into"]
        return current

    def _row_to_topic(self, row: sqlite3.Row) -> Topic:
        return Topic(
            id=row["id"],
            title=row["title"],
            scope=row["scope"],
            aliases=tuple(_loads(row["aliases"], [])),
            ticket_refs=tuple(_loads(row["ticket_refs"], [])),
            labels=self.topic_labels(row["id"]),
            created_at=row["created_at"],
            merged_into=row["merged_into"],
        )

    def get_topic(self, topic_id: str) -> Topic | None:
        row = self._execute("SELECT * FROM tt_topics WHERE id=?", (self.resolve_topic_id(topic_id),)).fetchone()
        return self._row_to_topic(row) if row else None

    def list_topics(self) -> list[Topic]:
        rows = self._execute("SELECT * FROM tt_topics WHERE merged_into IS NULL ORDER BY created_at, id").fetchall()
        return [self._row_to_topic(r) for r in rows]

    def topic_vectors(self) -> list[tuple[str, bytes]]:
        return [tuple(r) for r in self._execute(
            "SELECT id, embedding FROM tt_topics WHERE merged_into IS NULL AND embedding IS NOT NULL"
        )]

    def merge_topic_rows(self, keep_id: str, drop_id: str) -> None:
        self._execute("UPDATE tt_claims SET topic_id=? WHERE topic_id=?", (keep_id, drop_id))
        self._execute("UPDATE tt_events SET topic_id=? WHERE topic_id=?", (keep_id, drop_id))
        self._execute(
            "INSERT OR IGNORE INTO tt_topic_labels(topic_id, label) SELECT ?, label FROM tt_topic_labels WHERE topic_id=?",
            (keep_id, drop_id),
        )
        self._execute("DELETE FROM tt_topic_labels WHERE topic_id=?", (drop_id,))
        self._execute("UPDATE tt_topics SET merged_into=? WHERE id=?", (keep_id, drop_id))
        self._execute("UPDATE tt_relationships SET target_id=? WHERE target_id=?", (keep_id, drop_id))
        self._execute("UPDATE tt_saved_views SET entity_id=? WHERE entity_id=?", (keep_id, drop_id))

    # ------------------------------------------------------------------ labels (multi-label grouping)
    def add_topic_labels(self, topic_id: str, labels: Iterable[str]) -> None:
        for label in labels:
            self._execute(
                "INSERT OR IGNORE INTO tt_topic_labels(topic_id, label) VALUES (?, ?)", (topic_id, label.strip())
            )

    def remove_topic_labels(self, topic_id: str, labels: Iterable[str]) -> None:
        for label in labels:
            self._execute("DELETE FROM tt_topic_labels WHERE topic_id=? AND label=?", (topic_id, label.strip()))

    def topic_labels(self, topic_id: str) -> tuple[str, ...]:
        """Manual labels plus labels inherited from the topic's active claims (always derived, never stale)."""
        labels = {r["label"] for r in self._execute("SELECT label FROM tt_topic_labels WHERE topic_id=?", (topic_id,))}
        for row in self._execute(
            "SELECT labels FROM tt_claims WHERE topic_id=? AND superseded=0 AND labels != '[]'", (topic_id,)
        ):
            labels.update(_loads(row["labels"], []))
        return tuple(sorted(labels))

    # ------------------------------------------------------------------ events
    def insert_event(self, topic_id: str, claim: Claim) -> str:
        eid = _new_id()
        self._execute(
            """INSERT INTO tt_events(id, topic_id, kind, modality, subject, assertion, scope, certainty, effective_at,
                                     sort_at, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (
                eid,
                topic_id,
                str(claim.kind),
                str(claim.modality),
                claim.subject,
                claim.assertion,
                claim.scope,
                str(claim.certainty),
                claim.effective_at,
                claim.effective_at or claim.recorded_at,
                _now(),
            ),
        )
        return eid

    def add_evidence(self, event_id: str, claim_id: str, role: EvidenceRole, detail: str | None = None) -> None:
        self._execute(
            "INSERT INTO tt_evidence(event_id, claim_id, role, detail, created_at) VALUES (?,?,?,?,?)",
            (event_id, claim_id, str(role), detail, _now()),
        )

    def remove_evidence(self, claim_id: str) -> str | None:
        event_id = self.event_id_for_claim(claim_id)
        self._execute("DELETE FROM tt_evidence WHERE claim_id=?", (claim_id,))
        return event_id

    def event_id_for_claim(self, claim_id: str) -> str | None:
        row = self._execute("SELECT event_id FROM tt_evidence WHERE claim_id=?", (claim_id,)).fetchone()
        return row["event_id"] if row else None

    def set_event_flags(
        self, event_id: str, *, dismissed: bool | None = None, merged_into: str | None = None, topic_id: str | None = None
    ) -> None:
        if dismissed is not None:
            self._execute("UPDATE tt_events SET dismissed=? WHERE id=?", (1 if dismissed else 0, event_id))
        if merged_into is not None:
            self._execute("UPDATE tt_events SET merged_into=? WHERE id=?", (merged_into, event_id))
        if topic_id is not None:
            self._execute("UPDATE tt_events SET topic_id=? WHERE id=?", (topic_id, event_id))

    def move_evidence(self, from_event: str, to_event: str) -> None:
        self._execute(
            "UPDATE tt_evidence SET event_id=?, role=CASE WHEN role='origin' THEN 'duplicate' ELSE role END WHERE event_id=?",
            (to_event, from_event),
        )

    def recompute_event(self, event_id: str) -> None:
        """Derive an event's displayed fields from its active supporting evidence (order-independent)."""
        row = self._execute("SELECT dismissed, merged_into FROM tt_events WHERE id=?", (event_id,)).fetchone()
        if row is None:
            return
        rows = self._execute(
            self._CLAIM_SELECT + " JOIN tt_evidence ev ON ev.claim_id=c.id WHERE ev.event_id=? AND ev.role IN (?, ?)",
            (event_id, *[str(r) for r in SUPPORT_ROLES]),
        ).fetchall()
        support = [r for r in rows if not r["superseded"]]
        if not support or row["dismissed"] or row["merged_into"]:
            self._execute("UPDATE tt_events SET active=0 WHERE id=?", (event_id,))
            return
        primary = min(
            support,
            key=lambda r: (
                0 if r["attribution"] == Attribution.ORIGINAL else 1,
                r["effective_at"] or r["recorded_at"],
                r["source"],
                r["item_id"],
                r["revision_rank"],
                r["ordinal"],
            ),
        )
        effective = [r["effective_at"] for r in support if r["effective_at"]]
        effective_at = min(effective) if effective else None
        sort_at = effective_at or min(r["recorded_at"] for r in support)
        self._execute(
            """UPDATE tt_events SET kind=?, modality=?, subject=?, assertion=?, scope=?, certainty=?,
                                    effective_at=?, sort_at=?, active=1 WHERE id=?""",
            (
                primary["kind"],
                primary["modality"],
                primary["subject"],
                primary["assertion"],
                primary["scope"],
                primary["certainty"],
                effective_at,
                sort_at,
                event_id,
            ),
        )

    def _evidence_for(self, event_ids: list[str]) -> dict[str, list[Evidence]]:
        out: dict[str, list[Evidence]] = {eid: [] for eid in event_ids}
        if not event_ids:
            return out
        marks = ",".join("?" * len(event_ids))
        rows = self._execute(
            f"""SELECT ev.event_id, ev.role, ev.detail, c.id AS claim_id, c.quote, c.attribution, c.effective_at, c.topic_id,
                       (SELECT ref FROM tt_event_refs WHERE claim_id=c.id AND relation='key') AS event_key,
                       c.superseded, r.source, r.item_id, r.revision, r.link, r.recorded_at
                FROM tt_evidence ev JOIN tt_claims c ON c.id=ev.claim_id JOIN tt_records r ON r.id=c.record_id
                WHERE ev.event_id IN ({marks}) ORDER BY r.recorded_at, r.source, r.item_id""",
            event_ids,
        ).fetchall()
        for r in rows:
            out[r["event_id"]].append(
                Evidence(
                    claim_id=r["claim_id"],
                    role=EvidenceRole(r["role"]),
                    source=r["source"],
                    item_id=r["item_id"],
                    revision=r["revision"],
                    link=r["link"],
                    quote=r["quote"],
                    attribution=Attribution(r["attribution"]),
                    recorded_at=r["recorded_at"],
                    effective_at=r["effective_at"],
                    superseded=bool(r["superseded"]),
                    detail=r["detail"],
                    topic_id=r["topic_id"],
                    event_key=r["event_key"],
                )
            )
        return out

    def _rows_to_events(self, rows: list[sqlite3.Row]) -> list[Event]:
        evidence = self._evidence_for([r["id"] for r in rows])
        return [
            Event(
                id=r["id"],
                topic_id=r["topic_id"],
                kind=ClaimKind(r["kind"]),
                modality=Modality(r["modality"]),
                subject=r["subject"],
                assertion=r["assertion"],
                scope=r["scope"],
                certainty=Certainty(r["certainty"]),
                effective_at=r["effective_at"],
                sort_at=r["sort_at"],
                active=bool(r["active"]),
                dismissed=bool(r["dismissed"]),
                merged_into=r["merged_into"],
                evidence=evidence[r["id"]],
                event_keys=tuple(sorted({ev.event_key for ev in evidence[r["id"]] if ev.event_key and not ev.superseded})),
            )
            for r in rows
        ]

    def get_event(self, event_id: str) -> Event | None:
        rows = self._execute("SELECT * FROM tt_events WHERE id=?", (event_id,)).fetchall()
        events = self._rows_to_events(rows)
        return events[0] if events else None

    def events_for_topic(self, topic_id: str, *, active_only: bool = True) -> list[Event]:
        tid = self.resolve_topic_id(topic_id)
        live = " AND c.superseded=0" if active_only else ""
        sql = f"""SELECT e.* FROM tt_events e WHERE EXISTS (
                    SELECT 1 FROM tt_evidence ev JOIN tt_claims c ON c.id=ev.claim_id
                    WHERE ev.event_id=e.id {live} AND ((c.topic_id=? AND NOT EXISTS (
                      SELECT 1 FROM tt_relationships r WHERE r.claim_id=c.id AND r.role='concerns_outcome'
                      AND r.target_id=c.topic_id)) OR EXISTS (
                      SELECT 1 FROM tt_relationships r WHERE r.claim_id=c.id AND r.role='concerns_outcome'
                      AND r.target_id=? AND (r.valid_from IS NULL OR r.valid_from<=e.sort_at)
                      AND (r.valid_to IS NULL OR e.sort_at<r.valid_to))))"""
        if active_only:
            sql += " AND e.active=1"
        else:
            sql += " OR e.topic_id=?"
        rows = self._execute(sql + " ORDER BY sort_at, id", (tid, tid) if active_only else (tid, tid, tid)).fetchall()
        return self._rows_to_events(rows)

    def active_events(self) -> list[Event]:
        return self._rows_to_events(self._execute("SELECT * FROM tt_events WHERE active=1 ORDER BY sort_at,id").fetchall())

    def events_by_ids(self, ids: list[str]) -> list[Event]:
        if not ids:
            return []
        marks = ",".join("?" * len(ids))
        events = self._rows_to_events(self._execute(f"SELECT * FROM tt_events WHERE id IN ({marks})", ids).fetchall())
        by_id = {e.id: e for e in events}
        return [by_id[i] for i in ids if i in by_id]

    def search_ids(self, text: str, limit: int) -> list[str]:
        # Quote individual terms: user prose is never an FTS query expression.
        terms = list(dict.fromkeys(re.findall(r"\w+", text.casefold())))[:64]
        if not terms or limit <= 0:
            return []
        query = " OR ".join(f'"{term}"' for term in terms)
        rows = self._execute("""SELECT ev.event_id FROM tt_claim_fts f JOIN tt_claims c ON c.rowid=f.rowid
                                JOIN tt_evidence ev ON ev.claim_id=c.id JOIN tt_events e ON e.id=ev.event_id
                                WHERE tt_claim_fts MATCH ? AND c.superseded=0 AND e.active=1 ORDER BY f.rank""", (query,))
        ids: dict[str, None] = {}
        for r in rows:
            ids[r["event_id"]] = None
            if len(ids) == limit:
                break
        return list(ids)

    def candidate_scores(self, claim: Claim, topic_id: str, limit: int) -> dict[str, float]:
        scores: dict[str, float] = {}
        sql = """SELECT DISTINCT ev.event_id FROM tt_evidence ev JOIN tt_claims c ON c.id=ev.claim_id
                 JOIN tt_events e ON e.id=ev.event_id WHERE c.superseded=0 AND e.active=1 AND """

        def score(where: str, args: tuple[Any, ...], weight: float) -> None:
            for row in self._execute(sql + where, args):
                eid = row["event_id"]
                scores[eid] = scores.get(eid, 0) + weight

        score("c.topic_id=?", (topic_id,), 1)
        score("lower(c.subject)=lower(?) AND lower(c.assertion)=lower(?)", (claim.subject, claim.assertion), 12)
        if claim.event_key:
            score("c.id IN (SELECT claim_id FROM tt_event_refs WHERE relation='key' AND ref=?)", (claim.event_key,), 30)
        if claim.ticket_refs:
            score("EXISTS (SELECT 1 FROM json_each(c.ticket_refs) WHERE value IN (SELECT value FROM json_each(?)))",
                  (_dumps(claim.ticket_refs),), 4)
        if claim.thread_id:
            score("c.record_id IN (SELECT id FROM tt_records WHERE source=? AND thread_id=?)",
                  (claim.source, claim.thread_id), 0.5)
        meta = self._execute("SELECT metadata FROM tt_records WHERE id=?", (claim.record_id,)).fetchone()
        for ref in _loads(meta["metadata"], {}).get("quoted_records", ()) or ():
            if isinstance(ref, str):
                score("c.record_id IN (SELECT id FROM tt_records WHERE link=?)", (ref,), 5)
            elif isinstance(ref, dict) and {"source", "item_id", "revision"} <= ref.keys():
                score("c.record_id IN (SELECT id FROM tt_records WHERE source=? AND item_id=? AND revision=?)",
                      (ref["source"], ref["item_id"], str(ref["revision"])), 5)
        score("""c.id IN (SELECT r.claim_id FROM tt_relationships r JOIN tt_relationships q
                 ON r.target_id=q.target_id AND r.role=q.role WHERE q.claim_id=?)""", (claim.id,), 3)
        for rank, eid in enumerate(self.search_ids(claim.text, limit)):
            scores[eid] = scores.get(eid, 0) + 2 + 1 / (1 + rank)
        return scores

    def event_claim_vectors(self, topic_id: str | None = None) -> list[tuple[str, bytes]]:
        """(event_id, packed vector) for every active claim backing an active event."""
        return [tuple(r) for r in self._execute(
            """SELECT ev.event_id, c.embedding FROM tt_evidence ev
               JOIN tt_claims c ON c.id=ev.claim_id JOIN tt_events e ON e.id=ev.event_id
               WHERE e.active=1 AND c.superseded=0 AND c.embedding IS NOT NULL"""
            + (" AND e.topic_id=?" if topic_id is not None else ""),
            (topic_id,) if topic_id is not None else (),
        )]

    # ------------------------------------------------------------------ links
    def add_link(self, from_event: str, to_event: str, relation: str,
                 *, support: tuple[str, str] | None = None) -> str | None:
        if from_event == to_event:
            return None
        if relation == "conflicts_with" and self._execute(
            "SELECT 1 FROM tt_links WHERE from_event=? AND to_event=? AND relation=?", (to_event, from_event, relation)
        ).fetchone():
            from_event, to_event = to_event, from_event
            if support:
                support = (support[1], support[0])
        self._execute(
            "INSERT OR IGNORE INTO tt_links(id, from_event, to_event, relation, created_at) VALUES (?,?,?,?,?)",
            (_new_id(), from_event, to_event, relation, _now()),
        )
        link_id = self._execute("SELECT id FROM tt_links WHERE from_event=? AND to_event=? AND relation=?",
                                (from_event, to_event, relation)).fetchone()["id"]
        if support:
            self._execute("INSERT OR IGNORE INTO tt_link_support VALUES(?,?,?)", (link_id, *support))
        return link_id

    def declared_counterparts(self, claim_id: str) -> set[str]:
        """A declared resolution or conflict is another event, never a duplicate, in either import order."""
        rows = self._execute("""SELECT DISTINCT ev.event_id FROM tt_event_refs q JOIN tt_event_refs r ON r.ref=q.ref
                                JOIN tt_evidence ev ON ev.claim_id=r.claim_id JOIN tt_claims c ON c.id=r.claim_id
                                WHERE q.claim_id=? AND c.superseded=0 AND (r.relation='key') != (q.relation='key')""",
                             (claim_id,))
        return {r["event_id"] for r in rows}

    def link_references(self, claim_id: str) -> None:
        """Join declared fact references in both directions, including a target that arrived last."""
        rows = self._execute("""SELECT a.claim_id AS src,b.claim_id AS dst,a.relation,x.event_id AS f,y.event_id AS t
                                FROM tt_event_refs a JOIN tt_event_refs b ON b.ref=a.ref AND b.relation='key'
                                JOIN tt_evidence x ON x.claim_id=a.claim_id JOIN tt_evidence y ON y.claim_id=b.claim_id
                                WHERE a.relation!='key' AND (a.claim_id=? OR b.claim_id=?)""", (claim_id, claim_id))
        for r in rows:
            self.add_link(r["f"], r["t"], r["relation"], support=(r["src"], r["dst"]))

    def relink_claim(self, claim_id: str) -> None:
        rows = self._execute("""SELECT s.*,l.relation,x.event_id AS f,y.event_id AS t
                                FROM tt_link_support s JOIN tt_links l ON l.id=s.link_id
                                JOIN tt_evidence x ON x.claim_id=s.from_claim JOIN tt_evidence y ON y.claim_id=s.to_claim
                                WHERE (s.from_claim=? OR s.to_claim=?) AND (x.event_id!=l.from_event OR y.event_id!=l.to_event)""",
                             (claim_id, claim_id)).fetchall()
        for r in rows:
            self.add_link(r["f"], r["t"], r["relation"], support=(r["from_claim"], r["to_claim"]))

    def redirect_links(self, from_event: str, to_event: str) -> None:
        for r in self._execute("SELECT * FROM tt_links WHERE from_event=? OR to_event=?", (from_event, from_event)).fetchall():
            src = to_event if r["from_event"] == from_event else r["from_event"]
            dst = to_event if r["to_event"] == from_event else r["to_event"]
            if src == dst:
                continue
            link_id = self.add_link(src, dst, r["relation"])
            for pair in self._execute("SELECT from_claim,to_claim FROM tt_link_support WHERE link_id=?", (r["id"],)):
                self.add_link(src, dst, r["relation"], support=(pair["from_claim"], pair["to_claim"]))
            if r["resolved"] and link_id:
                self.resolve_link(link_id)

    def links_for_events(self, event_ids: list[str]) -> list[EventLink]:
        if not event_ids:
            return []
        marks = ",".join("?" * len(event_ids))
        rows = self._execute(
            f"""SELECT l.* FROM tt_links l JOIN tt_events f ON f.id=l.from_event JOIN tt_events t ON t.id=l.to_event
                WHERE f.active=1 AND t.active=1 AND (from_event IN ({marks}) OR to_event IN ({marks}))
                AND (l.relation!='resolves' OR (f.modality='reported' AND f.certainty!='uncertain'))
                AND (l.relation!='conflicts_with' OR (f.modality=t.modality
                     AND (f.scope IS NULL OR t.scope IS NULL OR lower(f.scope)=lower(t.scope))
                     AND (f.effective_at IS NULL OR t.effective_at IS NULL OR f.effective_at=t.effective_at)))
                AND (
                  NOT EXISTS (SELECT 1 FROM tt_link_support s WHERE s.link_id=l.id) OR EXISTS (
                    SELECT 1 FROM tt_link_support s JOIN tt_evidence x ON x.claim_id=s.from_claim
                    JOIN tt_evidence y ON y.claim_id=s.to_claim JOIN tt_claims a ON a.id=x.claim_id
                    JOIN tt_claims b ON b.id=y.claim_id WHERE s.link_id=l.id AND x.event_id=l.from_event
                    AND y.event_id=l.to_event AND a.superseded=0 AND b.superseded=0))""", [*event_ids, *event_ids]
        ).fetchall()
        return [
            EventLink(r["id"], r["from_event"], r["to_event"], r["relation"], bool(r["resolved"])) for r in rows
        ]

    def get_link(self, link_id: str) -> EventLink | None:
        r = self._execute("SELECT * FROM tt_links WHERE id=?", (link_id,)).fetchone()
        return EventLink(r["id"], r["from_event"], r["to_event"], r["relation"], bool(r["resolved"])) if r else None

    def resolve_link(self, link_id: str) -> None:
        self._execute("UPDATE tt_links SET resolved=1 WHERE id=?", (link_id,))

    # ------------------------------------------------------------------ reviews & corrections
    def add_review(self, claim_id: str, stage: str, candidates: list[str], reason: str) -> str:
        rid = _new_id()
        self._execute(
            "INSERT INTO tt_reviews(id, claim_id, stage, candidates, reason, created_at) VALUES (?,?,?,?,?,?)",
            (rid, claim_id, stage, _dumps(candidates), reason, _now()),
        )
        return rid

    def _row_to_review(self, r: sqlite3.Row) -> ReviewItem:
        return ReviewItem(
            id=r["id"],
            claim_id=r["claim_id"],
            stage=r["stage"],
            candidates=_loads(r["candidates"], []),
            reason=r["reason"],
            status=r["status"],
            resolution=_loads(r["resolution"], {}),
            created_at=r["created_at"],
        )

    def get_review(self, review_id: str) -> ReviewItem | None:
        r = self._execute("SELECT * FROM tt_reviews WHERE id=?", (review_id,)).fetchone()
        return self._row_to_review(r) if r else None

    def open_review_id(self, claim_id: str) -> str | None:
        row = self._execute("SELECT id FROM tt_reviews WHERE claim_id=? AND status='open' ORDER BY rowid LIMIT 1",
                            (claim_id,)).fetchone()
        return row["id"] if row else None

    def list_reviews(self, status: str | None = "open") -> list[ReviewItem]:
        if status is None:
            rows = self._execute("SELECT * FROM tt_reviews ORDER BY created_at, rowid").fetchall()
        else:
            rows = self._execute(
                "SELECT * FROM tt_reviews WHERE status=? ORDER BY created_at, rowid", (status,)
            ).fetchall()
        return [self._row_to_review(r) for r in rows]

    def close_review(self, review_id: str, resolution: dict[str, Any]) -> None:
        self._execute(
            "UPDATE tt_reviews SET status='resolved', resolution=?, resolved_at=? WHERE id=?",
            (_dumps(resolution), _now(), review_id),
        )

    def log_correction(self, action: str, payload: dict[str, Any]) -> None:
        self._execute(
            "INSERT INTO tt_corrections(id, action, payload, created_at) VALUES (?,?,?,?)",
            (_new_id(), action, _dumps(payload), _now()),
        )

    def corrections(self) -> list[dict[str, Any]]:
        rows = self._execute("SELECT * FROM tt_corrections ORDER BY created_at, rowid").fetchall()
        return [{"action": r["action"], "payload": _loads(r["payload"], {}), "created_at": r["created_at"]} for r in rows]

    # ------------------------------------------------------------------ entities and view rules
    @staticmethod
    def _entity(row: sqlite3.Row) -> Entity:
        return Entity(row["id"], EntityKind(row["kind"]), row["name"], tuple(_loads(row["aliases"], [])),
                      tuple(_loads(row["external_ids"], [])))

    def get_entity(self, entity_id: str) -> Entity | None:
        row = self._execute("SELECT * FROM tt_entities WHERE id=?", (entity_id,)).fetchone()
        return self._entity(row) if row else None

    def put_entity(self, entity: Entity) -> None:
        if not entity.id.strip() or not entity.name.strip():
            raise ValueError("Entities require an ID and a name.")
        existing = self.get_entity(entity.id)
        if existing and existing.kind != entity.kind:
            raise ValueError(f"{entity.id} already identifies a {existing.kind}")
        self._execute("""INSERT INTO tt_entities(id,kind,name,aliases,external_ids) VALUES(?,?,?,?,?)
                         ON CONFLICT(id) DO UPDATE SET name=excluded.name, aliases=excluded.aliases,
                         external_ids=excluded.external_ids""",
                      (entity.id, EntityKind(entity.kind), entity.name, _dumps(entity.aliases), _dumps(entity.external_ids)))

    def entity_candidates(self, ref: str, kind: EntityKind) -> list[str]:
        exact = self.get_entity(ref)
        if exact and exact.kind == kind:
            return [self.resolve_topic_id(ref) if kind == EntityKind.OUTCOME else ref]
        rows = self._execute("""SELECT e.* FROM tt_entities e LEFT JOIN tt_topics t ON t.id=e.id
                                WHERE e.kind=? AND t.merged_into IS NULL ORDER BY e.id""", (kind,))
        external, aliases = [], []
        for row in rows:
            entity = self._entity(row)
            if ref in entity.external_ids:
                external.append(entity.id)
            if any(ref.casefold() == name.casefold() for name in (entity.name, *entity.aliases)):
                aliases.append(entity.id)
        return external or aliases

    def find_entity(self, ref: str) -> Entity | None:
        """Look up by ID, else by the one entity carrying that external ID, name or alias."""
        exact = self.get_entity(self.resolve_topic_id(ref))
        if exact:
            return exact
        ids = sorted({i for kind in EntityKind for i in self.entity_candidates(ref, kind)})
        if len(ids) > 1:
            raise ValueError(f"{ref!r} matches several entities; use one of the IDs {ids}")
        return self.get_entity(ids[0]) if ids else None

    def create_entity(self, name: str, kind: EntityKind) -> str:
        """Register a name seen for the first time under a readable, unused ID."""
        slug = re.sub(r"\W+", "-", name.casefold()).strip("-") or str(kind)
        entity_id = next(i for i in (slug, f"{kind}-{slug}", f"{slug}-{_new_id()[:8]}") if not self.get_entity(i))
        self.put_entity(Entity(entity_id, kind, name.strip()))
        return entity_id

    def add_relationships(self, claim: Claim, edges: Iterable[Relationship], *, create_missing: bool = False) -> None:
        """Resolve each edge. A reference matching several entities goes to review; one matching none is a new
        entity when `create_missing`, except an unknown outcome, which is left to topic routing."""
        endpoints = []
        known: set[str] = set()

        def candidates(ref: str, kind: EntityKind) -> list[str]:
            ids = self.entity_candidates(ref, kind)
            if not ids and create_missing and kind != EntityKind.OUTCOME and ref.strip():
                ids = [self.create_entity(ref, kind)]
            return ids

        for edge in edges:
            subject_kind, target_kind = ENDPOINTS[edge.role]
            targets = candidates(edge.target, target_kind)
            if not targets and create_missing and edge.role == Role.CONCERNS_OUTCOME:
                continue
            subjects = candidates(edge.subject, subject_kind) if subject_kind and edge.subject else []
            for matches in (targets, subjects):
                if len(matches) == 1:
                    known.add(matches[0])
            endpoints.append((edge, subjects, targets))
        contextual = set(known)
        if any(len(ids) > 1 for _, s, t in endpoints for ids in (s, t)):
            for rel in self.relationships():
                if rel.subject_id and rel.applies_at(claim.effective_at or claim.recorded_at):
                    if rel.subject_id in known:
                        contextual.add(rel.target_id)
                    if rel.target_id in known:
                        contextual.add(rel.subject_id)

        def resolve(ref: str | None, ids: list[str], role: Role) -> tuple[str | None, str | None]:
            if ref is None:
                return None, None
            matches = [i for i in ids if i in known] or [i for i in ids if i in contextual] or ids
            if len(matches) == 1:
                return matches[0], None
            review = self.add_review(claim.id, "entity", matches, f"Unresolved {role} reference: {ref}")
            return None, review

        for edge, subjects, targets in endpoints:
            subject, sr = resolve(edge.subject, subjects, edge.role)
            target, tr = resolve(edge.target, targets, edge.role)
            self._execute("""INSERT INTO tt_relationships(id,claim_id,role,subject_ref,target_ref,subject_id,target_id,
                             subject_review,target_review,valid_from,valid_to) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                          (_new_id(), claim.id, edge.role, edge.subject, edge.target, subject, target,
                           sr, tr, edge.valid_from, edge.valid_to))

    def relationships(self, claim_id: str | None = None) -> list[SupportedRelationship]:
        """Resolved edges only. With no claim filter, return just the ones supporting live events."""
        sql = "SELECT r.* FROM tt_relationships r"
        if claim_id is None:
            sql += """ JOIN tt_claims c ON c.id=r.claim_id JOIN tt_evidence ev ON ev.claim_id=c.id
                       JOIN tt_events e ON e.id=ev.event_id WHERE c.superseded=0 AND e.active=1"""
        else:
            sql += " WHERE r.claim_id=?"
        rows = self._execute(sql + " AND target_id IS NOT NULL AND (subject_ref IS NULL OR subject_id IS NOT NULL)",
                             () if claim_id is None else (claim_id,))
        return [SupportedRelationship(r["id"], r["claim_id"], Role(r["role"]), r["target_id"], r["subject_id"],
                                      r["valid_from"], r["valid_to"]) for r in rows]

    def projects_by_topic(self, at: str) -> dict[str, set[str]]:
        rows = self._execute("""SELECT r.role,r.subject_id,r.target_id,c.topic_id FROM tt_relationships r
                                JOIN tt_claims c ON c.id=r.claim_id JOIN tt_evidence ev ON ev.claim_id=c.id
                                JOIN tt_events e ON e.id=ev.event_id WHERE c.superseded=0 AND e.active=1
                                AND r.role IN ('tracks_outcome','concerns_project') AND r.target_id IS NOT NULL
                                AND (r.valid_from IS NULL OR r.valid_from<=?) AND (r.valid_to IS NULL OR ?<r.valid_to)""",
                             (at, at))
        groups: dict[str, set[str]] = {}
        for r in rows:
            if r["role"] == Role.CONCERNS_PROJECT:
                groups.setdefault(r["topic_id"], set()).add(r["target_id"])
            elif r["subject_id"]:
                groups.setdefault(r["target_id"], set()).add(r["subject_id"])
        return groups

    def resolve_entity_review(self, review: ReviewItem, entity_id: str) -> None:
        row = self._execute("SELECT * FROM tt_relationships WHERE subject_review=? OR target_review=?",
                            (review.id, review.id)).fetchone()
        if not row:
            raise ValueError("Not an entity review")
        subject = row["subject_review"] == review.id
        endpoint = "subject" if subject else "target"
        kind = ENDPOINTS[Role(row["role"])][0 if subject else 1]
        entity = self.get_entity(entity_id)
        if not entity or entity.kind != kind:
            raise ValueError(f"Expected a registered {kind} ID")
        self._execute(f"UPDATE tt_relationships SET {endpoint}_id=?, {endpoint}_review=NULL WHERE id=?",
                      (entity_id, row["id"]))
        self.close_review(review.id, {"entity_id": entity_id, "relationship_id": row["id"], "endpoint": endpoint})

    def pending_outcome(self, claim_id: str) -> str | None:
        row = self._execute("""SELECT target_review FROM tt_relationships WHERE claim_id=? AND role='concerns_outcome'
                               AND target_review IS NOT NULL LIMIT 1""", (claim_id,)).fetchone()
        return row["target_review"] if row else None

    def correct_role(self, relationship_id: str, role: Role) -> None:
        row = self._execute("SELECT role FROM tt_relationships WHERE id=?", (relationship_id,)).fetchone()
        if not row:
            raise KeyError(relationship_id)
        old = Role(row["role"])
        if ENDPOINTS[old] != ENDPOINTS[role]:
            raise ValueError(f"{role} requires different endpoint kinds from {old}")
        self._execute("UPDATE tt_relationships SET role=? WHERE id=?", (role, relationship_id))
        self.log_correction("correct_role", {"relationship_id": relationship_id, "from": old, "to": role})

    def save_view(self, name: str, entity_id: str, role: Role | None) -> None:
        self._execute("""INSERT INTO tt_saved_views VALUES(?,?,?) ON CONFLICT(name) DO UPDATE SET
                         entity_id=excluded.entity_id, role=excluded.role""", (name, entity_id, role))

    def view_rule(self, name: str) -> tuple[str, Role | None]:
        row = self._execute("SELECT entity_id,role FROM tt_saved_views WHERE name=?", (name,)).fetchone()
        if not row:
            raise KeyError(name)
        return row["entity_id"], Role(row["role"]) if row["role"] else None

"""Durable operational lifecycle for the diagnostic ARC-01 worker.

These delays govern retries and abandoned worker claims, not trading policy.
Attempt history remains append-only; lifecycle state controls scheduling.
"""
from __future__ import annotations

from datetime import datetime, timedelta
import sqlite3
import uuid

from neutralgrid.backtest.arc01_contract import utc


LEASE_SECONDS = 300
RETRY_INITIAL_SECONDS = 60
RETRY_MAX_SECONDS = 3600


class ShadowQueue:
    def __init__(self, db: sqlite3.Connection):
        self.db = db
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS request_lifecycle (
                request_id TEXT PRIMARY KEY,
                state TEXT NOT NULL CHECK(state IN ('ready','running','retry','blocked','complete')),
                reason TEXT NOT NULL DEFAULT '',
                attempts INTEGER NOT NULL DEFAULT 0,
                next_attempt_at TEXT,
                last_attempt_at TEXT,
                lease_token TEXT,
                lease_until TEXT
            );
        """)
        # Migrate the old queue without rewriting any request or result bodies.
        with self.db:
            self.db.execute("""INSERT OR IGNORE INTO request_lifecycle(request_id,state)
                SELECT r.id, CASE WHEN s.request_id IS NULL THEN 'ready' ELSE 'complete' END
                FROM requests r LEFT JOIN simulations s ON s.request_id=r.id""")

    def enqueue(self, request_id: str) -> None:
        """Called inside the request-registration transaction."""
        self.db.execute("INSERT OR IGNORE INTO request_lifecycle(request_id,state) VALUES (?,'ready')",
                        (request_id,))

    def state(self, request_id: str) -> str:
        row = self.db.execute("SELECT state FROM request_lifecycle WHERE request_id=?", (request_id,)).fetchone()
        if row is None:
            raise ValueError("unknown queued request")
        return str(row[0])

    def block(self, request_id: str, now: datetime, reason: str) -> bool:
        with self.db:
            changed = self.db.execute("""UPDATE request_lifecycle
                SET state='blocked',reason=?,lease_token=NULL,lease_until=NULL,next_attempt_at=NULL
                WHERE request_id=? AND state NOT IN ('blocked','complete')
                AND (state!='running' OR lease_until<=?)""", (reason, request_id, utc(now).isoformat()))
            return changed.rowcount == 1

    def claim(self, request_id: str, now: datetime) -> str | None:
        now = utc(now)
        token = uuid.uuid4().hex
        with self.db:
            updated = self.db.execute("""UPDATE request_lifecycle SET state='running',
                lease_token=?,lease_until=?,last_attempt_at=?,attempts=attempts+1
                WHERE request_id=? AND (
                    state='ready' OR (state='retry' AND next_attempt_at<=?)
                    OR (state='running' AND lease_until<=?))""",
                (token, (now + timedelta(seconds=LEASE_SECONDS)).isoformat(), now.isoformat(),
                 request_id, now.isoformat(), now.isoformat()))
            return token if updated.rowcount == 1 else None

    def owns(self, request_id: str, token: str) -> bool:
        return self.db.execute("""SELECT 1 FROM request_lifecycle
            WHERE request_id=? AND state='running' AND lease_token=?""", (request_id, token)).fetchone() is not None

    def finish(self, request_id: str, token: str, now: datetime) -> bool:
        utc(now)  # Reject malformed clocks even though completion has no retry time.
        with self.db:
            changed = self.db.execute("""UPDATE request_lifecycle SET state='complete',reason='',
                lease_token=NULL,lease_until=NULL,next_attempt_at=NULL
                WHERE request_id=? AND state='running' AND lease_token=?""", (request_id, token))
            return changed.rowcount == 1

    def retry(self, request_id: str, token: str, now: datetime, reason: str) -> bool:
        with self.db:
            row = self.db.execute("""SELECT attempts FROM request_lifecycle
                WHERE request_id=? AND state='running' AND lease_token=?""", (request_id, token)).fetchone()
            if row is None:
                return False
            delay = min(RETRY_MAX_SECONDS, RETRY_INITIAL_SECONDS * 2 ** min(max(int(row[0]) - 1, 0), 6))
            changed = self.db.execute("""UPDATE request_lifecycle SET state='retry',reason=?,
                next_attempt_at=?,lease_token=NULL,lease_until=NULL
                WHERE request_id=? AND state='running' AND lease_token=?""",
                (reason, (utc(now) + timedelta(seconds=delay)).isoformat(), request_id, token))
            return changed.rowcount == 1

    def counts(self) -> dict[str, int]:
        return {str(row[0]): int(row[1]) for row in self.db.execute(
            "SELECT state,COUNT(*) FROM request_lifecycle GROUP BY state")}

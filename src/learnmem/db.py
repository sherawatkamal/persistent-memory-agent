"""Accounts, sessions and short-term conversation state in SQLite.

Turns of a session are short-term state: they are erased when the session ends or expires. Only
memories accepted under the policy outlive a session. The audit log records events, never text.
"""

from __future__ import annotations

import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  id TEXT PRIMARY KEY, username TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (
  id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id), started_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS turns (
  session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  position INTEGER NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS audit (
  at REAL NOT NULL, user_id TEXT NOT NULL, event TEXT NOT NULL, memory_id TEXT);
"""


class SessionNotFound(KeyError):
    """No active session with this id belongs to the caller."""


class Database:
    def __init__(self, path: Path, session_ttl_s: float, clock: Callable[[], float] = time.time):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.connection.executescript(SCHEMA)
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.execute("PRAGMA secure_delete = ON")
        self.ttl, self.clock, self.lock = session_ttl_s, clock, threading.Lock()

    def _run(self, sql: str, *args: object) -> list[tuple[object, ...]]:
        with self.lock:
            return self.connection.execute(sql, args).fetchall()

    # Accounts

    def create_user(self, username: str, password_hash: str) -> str:
        user_id = uuid.uuid4().hex
        try:
            self._run("INSERT INTO users VALUES (?, ?, ?)", user_id, username, password_hash)
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"user {username!r} exists") from exc
        return user_id

    def find_user(self, username: str) -> tuple[str, str] | None:
        rows = self._run("SELECT id, password_hash FROM users WHERE username = ?", username)
        return (str(rows[0][0]), str(rows[0][1])) if rows else None

    def username(self, user_id: str) -> str | None:
        rows = self._run("SELECT username FROM users WHERE id = ?", user_id)
        return str(rows[0][0]) if rows else None

    # Sessions

    def start_session(self, user_id: str) -> str:
        self.expire()
        session_id = uuid.uuid4().hex
        self._run("INSERT INTO sessions VALUES (?, ?, ?)", session_id, user_id, self.clock())
        return session_id

    def check_session(self, user_id: str, session_id: str) -> None:
        self.expire()  # transcripts of expired sessions are erased on every request
        rows = self._run(
            "SELECT started_at FROM sessions WHERE id = ? AND user_id = ?", session_id, user_id
        )
        if not rows or self.clock() - float(rows[0][0]) > self.ttl:  # type: ignore[arg-type]
            raise SessionNotFound(session_id)

    def end_session(self, user_id: str, session_id: str) -> None:
        self.check_session(user_id, session_id)
        self._run("DELETE FROM sessions WHERE id = ?", session_id)

    def expire(self) -> None:
        self._run("DELETE FROM sessions WHERE started_at < ?", self.clock() - self.ttl)

    def add_turns(self, session_id: str, *turns: tuple[str, str]) -> None:
        rows = self._run("SELECT COUNT(*) FROM turns WHERE session_id = ?", session_id)
        start = int(rows[0][0])  # type: ignore[call-overload]
        for offset, (role, content) in enumerate(turns):
            self._run(
                "INSERT INTO turns VALUES (?, ?, ?, ?)", session_id, start + offset, role, content
            )

    def recent_turns(self, session_id: str, limit: int) -> list[tuple[str, str]]:
        rows = self._run(
            "SELECT role, content FROM turns WHERE session_id = ? ORDER BY position DESC LIMIT ?",
            session_id,
            limit,
        )
        return [(str(r), str(c)) for r, c in reversed(rows)]

    def clear_turns(self, user_id: str) -> None:
        """Erase the recent conversation of every session of a user."""
        self._run(
            "DELETE FROM turns WHERE session_id IN (SELECT id FROM sessions WHERE user_id = ?)",
            user_id,
        )

    # Audit

    def audit(self, user_id: str, event: str, memory_id: str | None = None) -> None:
        self._run("INSERT INTO audit VALUES (?, ?, ?, ?)", self.clock(), user_id, event, memory_id)

    def audit_log(self, user_id: str) -> list[dict[str, object]]:
        rows = self._run(
            "SELECT at, event, memory_id FROM audit WHERE user_id = ? ORDER BY at", user_id
        )
        return [{"at": a, "event": e, "memory_id": m} for a, e, m in rows]

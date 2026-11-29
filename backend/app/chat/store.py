"""
Saved chats, in one SQLite file (stdlib sqlite3, no server to run).

A chat is a list of messages. Each message has a role ("user" or
"assistant"), a kind, and a JSON payload:

    user/image          {"image": data-URL, "filename": str, "true_label": str | None}
    assistant/analysis  the full prediction (label, overlay, explanations, citations, ...)
    user/text           {"text": str}
    assistant/text      {"text": str, "citations": [...], "writer": str}

Every function opens its own short-lived connection, so it is safe to call
from FastAPI's worker threads.
"""
import json
import sqlite3
from contextlib import contextmanager
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "chats.db"
DEFAULT_TITLE = "New chat"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chats (
    id          TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    audience    TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id     TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    role        TEXT NOT NULL,
    kind        TEXT NOT NULL,
    payload     TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_by_chat ON messages(chat_id, id);
"""


class ChatStore:
    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(_SCHEMA)

    @contextmanager
    def _connect(self):
        """One transaction: commit on success, roll back on error, always close
        (an unclosed connection keeps the file locked on Windows)."""
        db = sqlite3.connect(self.db_path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    def create_chat(self, audience: str) -> dict:
        chat = {"id": uuid.uuid4().hex, "title": DEFAULT_TITLE, "audience": audience,
                "created_at": self._now()}
        chat["updated_at"] = chat["created_at"]
        with self._connect() as db:
            db.execute("INSERT INTO chats VALUES (:id, :title, :audience, :created_at, :updated_at)", chat)
        return chat

    def list_chats(self) -> list:
        with self._connect() as db:
            rows = db.execute("SELECT * FROM chats ORDER BY updated_at DESC, created_at DESC").fetchall()
        return [dict(r) for r in rows]

    def get_chat(self, chat_id: str) -> Optional[dict]:
        with self._connect() as db:
            row = db.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
            if row is None:
                return None
            msgs = db.execute("SELECT * FROM messages WHERE chat_id = ? ORDER BY id", (chat_id,)).fetchall()
        chat = dict(row)
        chat["messages"] = [self._message(m) for m in msgs]
        return chat

    def update_chat(self, chat_id: str, title: Optional[str] = None, audience: Optional[str] = None) -> bool:
        fields = {k: v for k, v in (("title", title), ("audience", audience)) if v is not None}
        if not fields:
            return self.get_chat(chat_id) is not None
        sets = ", ".join(f"{k} = :{k}" for k in fields)
        with self._connect() as db:
            cur = db.execute(f"UPDATE chats SET {sets} WHERE id = :id", {**fields, "id": chat_id})
        return cur.rowcount == 1

    def delete_chat(self, chat_id: str) -> bool:
        with self._connect() as db:
            cur = db.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
        return cur.rowcount == 1

    def add_messages(self, chat_id: str, messages: list, title_if_new: Optional[str] = None) -> list:
        """
        Append messages [(role, kind, payload), ...] in one transaction, bump the
        chat's updated_at, and give an untitled chat `title_if_new`.
        """
        now = self._now()
        saved = []
        with self._connect() as db:
            for role, kind, payload in messages:
                cur = db.execute(
                    "INSERT INTO messages (chat_id, role, kind, payload, created_at) VALUES (?, ?, ?, ?, ?)",
                    (chat_id, role, kind, json.dumps(payload), now),
                )
                saved.append({"id": cur.lastrowid, "role": role, "kind": kind, "payload": payload,
                              "created_at": now})
            db.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (now, chat_id))
            if title_if_new:
                db.execute("UPDATE chats SET title = ? WHERE id = ? AND title = ?",
                           (title_if_new[:60], chat_id, DEFAULT_TITLE))
        return saved

    def get_message(self, chat_id: str, message_id: int) -> Optional[dict]:
        with self._connect() as db:
            row = db.execute("SELECT * FROM messages WHERE chat_id = ? AND id = ?", (chat_id, message_id)).fetchone()
        return self._message(row) if row else None

    def update_message_payload(self, chat_id: str, message_id: int, payload: dict) -> bool:
        with self._connect() as db:
            cur = db.execute("UPDATE messages SET payload = ? WHERE chat_id = ? AND id = ?",
                             (json.dumps(payload), chat_id, message_id))
        return cur.rowcount == 1

    @staticmethod
    def _message(row) -> dict:
        return {"id": row["id"], "role": row["role"], "kind": row["kind"],
                "payload": json.loads(row["payload"]), "created_at": row["created_at"]}

"""Dual-layer conversational memory for the Agentic RAG graph.

Short-term state is a bounded in-process conversation buffer. Long-term state
is delegated to a LangChain-compatible vector store via a small adapter. In a
multi-worker deployment, replace ConversationBuffer with Redis/Postgres-backed
storage so a thread's buffer survives worker restarts.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
import re
import sqlite3
from threading import RLock
from typing import Any, Protocol
from uuid import uuid4


class LongTermStore(Protocol):
    def search(self, query: str, *, principal_id: str, k: int) -> list[dict[str, Any]]: ...
    def add(self, text: str, *, principal_id: str, metadata: dict[str, Any]) -> str: ...


@dataclass
class Turn:
    user: str
    assistant: str


class ConversationBuffer:
    """Keep the latest N exchanges per principal and thread, in process memory."""

    def __init__(self, max_turns: int = 8) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1")
        self.max_turns = max_turns
        self._turns: dict[tuple[str, str], list[Turn]] = {}
        self._lock = RLock()

    def get(self, principal_id: str, thread_id: str) -> list[dict[str, str]]:
        with self._lock:
            turns = list(self._turns.get((principal_id, thread_id), []))
        return [{"user": turn.user, "assistant": turn.assistant} for turn in turns]

    def append(self, principal_id: str, thread_id: str, user: str, assistant: str) -> None:
        with self._lock:
            key = (principal_id, thread_id)
            turns = self._turns.setdefault(key, [])
            turns.append(Turn(user=user, assistant=assistant))
            self._turns[key] = turns[-self.max_turns :]


class SQLiteConversationBuffer:
    """Persistent short-term buffer for a local app; scoped by principal + thread."""

    def __init__(self, path: str = "./data/conversations.sqlite3", *, max_turns: int = 8) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1")
        self.path = path
        self.max_turns = max_turns
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with sqlite3.connect(self.path) as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS conversation_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    principal_id TEXT NOT NULL,
                    thread_id TEXT NOT NULL,
                    user_text TEXT NOT NULL,
                    assistant_text TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )"""
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_turns_principal_thread ON conversation_turns(principal_id, thread_id, id)"
            )

    def get(self, principal_id: str, thread_id: str) -> list[dict[str, str]]:
        with sqlite3.connect(self.path) as connection:
            rows = connection.execute(
                """SELECT user_text, assistant_text FROM conversation_turns
                   WHERE principal_id = ? AND thread_id = ? ORDER BY id DESC LIMIT ?""",
                (principal_id, thread_id, self.max_turns),
            ).fetchall()
        return [{"user": user, "assistant": assistant} for user, assistant in reversed(rows)]

    def append(self, principal_id: str, thread_id: str, user: str, assistant: str) -> None:
        with sqlite3.connect(self.path) as connection:
            connection.execute(
                "INSERT INTO conversation_turns (principal_id, thread_id, user_text, assistant_text) VALUES (?, ?, ?, ?)",
                (principal_id, thread_id, user, assistant),
            )
            connection.execute(
                """DELETE FROM conversation_turns WHERE principal_id = ? AND thread_id = ?
                   AND id NOT IN (SELECT id FROM conversation_turns WHERE principal_id = ?
                                  AND thread_id = ? ORDER BY id DESC LIMIT ?)""",
                (principal_id, thread_id, principal_id, thread_id, self.max_turns),
            )


class SQLitePreferenceStore:
    """Persist only preferences explicitly signaled by the user, per principal."""

    def __init__(self, path: str = "./data/conversations.sqlite3", *, max_preferences: int = 20) -> None:
        if max_preferences < 1:
            raise ValueError("max_preferences must be at least 1")
        self.path = path
        self.max_preferences = max_preferences
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with sqlite3.connect(self.path) as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS user_preferences (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    principal_id TEXT NOT NULL,
                    preference_text TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )"""
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_preferences_principal ON user_preferences(principal_id, id)"
            )

    def add(self, principal_id: str, preference_text: str) -> None:
        text = " ".join(preference_text.split()).strip()
        if not principal_id or not text:
            return
        with sqlite3.connect(self.path) as connection:
            connection.execute(
                "INSERT INTO user_preferences (principal_id, preference_text) VALUES (?, ?)",
                (principal_id, text[:500]),
            )
            connection.execute(
                """DELETE FROM user_preferences WHERE principal_id = ? AND id NOT IN
                   (SELECT id FROM user_preferences WHERE principal_id = ? ORDER BY id DESC LIMIT ?)""",
                (principal_id, principal_id, self.max_preferences),
            )

    def get(self, principal_id: str, *, limit: int = 10) -> list[str]:
        with sqlite3.connect(self.path) as connection:
            rows = connection.execute(
                "SELECT preference_text FROM user_preferences WHERE principal_id = ? ORDER BY id DESC LIMIT ?",
                (principal_id, limit),
            ).fetchall()
        return [str(row[0]) for row in reversed(rows)]


class LangChainVectorMemory:
    """Adapt a LangChain VectorStore to the LongTermStore interface.

    The store must support `similarity_search(..., filter=...)` and `add_texts`.
    Verify filter syntax and metadata filtering on the selected backend. The
    principal filter is required on every read and written to every memory.
    """

    def __init__(self, vector_store: Any, *, k: int = 4) -> None:
        self.vector_store = vector_store
        self.k = k

    def search(self, query: str, *, principal_id: str, k: int | None = None) -> list[dict[str, Any]]:
        docs = self.vector_store.similarity_search(
            query,
            k=k or self.k,
            filter={"principal_id": principal_id},
        )
        results = []
        for doc in docs:
            metadata = dict(doc.metadata or {})
            if metadata.get("principal_id") != principal_id:
                continue
            # Older versions stored unsupported recovery replies in the same
            # collection as grounded answers. Only recall memories linked to
            # source documents; retrieval memory is context, never evidence.
            if not metadata.get("source_refs"):
                continue
            results.append({
                "id": metadata.get("memory_id") or metadata.get("source_id"),
                "text": doc.page_content,
                "metadata": metadata,
            })
        return results

    def add(self, text: str, *, principal_id: str, metadata: dict[str, Any]) -> str:
        memory_id = f"memory:{uuid4()}"
        safe_metadata = {**metadata, "principal_id": principal_id, "memory_id": memory_id, "source": "conversation_memory"}
        self.vector_store.add_texts([text], metadatas=[safe_metadata], ids=[memory_id])
        return memory_id


class DualLayerMemory:
    """Combine short-term turns, grounded Q&A memories, and explicit preferences."""

    def __init__(
        self,
        long_term_store: LongTermStore,
        *,
        buffer: ConversationBuffer | None = None,
        preference_store: SQLitePreferenceStore | None = None,
    ) -> None:
        self.buffer = buffer or ConversationBuffer()
        self.long_term_store = long_term_store
        self.preference_store = preference_store

    def load(self, question: str, *, principal_id: str, thread_id: str) -> dict[str, Any]:
        return {
            "recent_turns": self.buffer.get(principal_id, thread_id),
            "long_term_hits": self.long_term_store.search(question, principal_id=principal_id),
            "preferences": self.preference_store.get(principal_id) if self.preference_store else [],
        }

    def save_explicit_preference(
        self, text: str, *, principal_id: str, thread_id: str
    ) -> str | None:
        """Save a clearly stated preference without treating it as a RAG query."""
        preference = _explicit_preference(text)
        if not preference:
            return None
        if self.preference_store:
            self.preference_store.add(principal_id, preference)
        self.buffer.append(
            principal_id,
            thread_id,
            text,
            f"I'll remember that preference: {preference}.",
        )
        return preference

    def remember(
        self,
        question: str,
        answer: str,
        *,
        principal_id: str,
        thread_id: str,
        source_refs: list[dict[str, str]],
        store_long_term: bool = True,
    ) -> None:
        self.buffer.append(principal_id, thread_id, question, answer)
        preference = _explicit_preference(question)
        if preference and self.preference_store:
            self.preference_store.add(principal_id, preference)
        if not store_long_term:
            return
        # Persist a compact exchange. Keep source references in metadata so a
        # recalled memory can lead back to the original knowledge documents.
        self.long_term_store.add(
            f"User asked: {question}\nAssistant answered: {answer}",
            principal_id=principal_id,
            metadata={"thread_id": thread_id, "source_refs": source_refs},
        )


def _explicit_preference(text: str) -> str | None:
    """Extract only clear user-authored preference/remember instructions."""
    patterns = (
        r"\bremember(?:\s+that)?\s+(.+)",
        r"\bi\s+prefer\s+(.+)",
        r"\bmy\s+preference\s+is\s+(.+)",
        r"\bfor\s+future\s+(?:answers|responses|chats),?\s+(.+)",
    )
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if match:
            preference = re.split(r"[.!?\n]", match.group(1), maxsplit=1)[0].strip(" \t\"'`.,;:")
            if preference:
                return preference[:500]
    return None

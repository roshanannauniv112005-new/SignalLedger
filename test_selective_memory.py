"""Offline checks for explicit, principal-scoped preference memory."""
import tempfile
import unittest
from pathlib import Path

from memory import DualLayerMemory, SQLiteConversationBuffer, SQLitePreferenceStore
from orchestration import answer_question


class FakeLongTermStore:
    def __init__(self):
        self.entries = []

    def search(self, query, *, principal_id, k=4):
        return []

    def add(self, text, *, principal_id, metadata):
        self.entries.append((text, principal_id, metadata))
        return str(len(self.entries))


class PreferenceMemoryTests(unittest.TestCase):
    def test_only_explicit_preferences_persist_and_are_principal_scoped(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "memory.sqlite3")
            preferences = SQLitePreferenceStore(path)
            memory = DualLayerMemory(
                FakeLongTermStore(),
                buffer=SQLiteConversationBuffer(path),
                preference_store=preferences,
            )
            memory.remember(
                "Remember that I prefer concise answers.", "Understood.",
                principal_id="user-a", thread_id="thread-1", source_refs=[], store_long_term=False,
            )
            memory.remember(
                "What are the project risks?", "There are two.",
                principal_id="user-a", thread_id="thread-1", source_refs=[], store_long_term=False,
            )
            self.assertEqual(preferences.get("user-a"), ["I prefer concise answers"])
            self.assertEqual(preferences.get("user-b"), [])

    def test_remember_command_is_saved_without_rag_retrieval(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "memory.sqlite3")
            preferences = SQLitePreferenceStore(path)
            memory = DualLayerMemory(
                FakeLongTermStore(),
                buffer=SQLiteConversationBuffer(path),
                preference_store=preferences,
            )
            retrieval_calls = []

            result = answer_question(
                llm=None,
                retriever=lambda query, **kwargs: retrieval_calls.append(query) or [],
                memory=memory,
                question="Remember that I prefer concise answers.",
                principal_id="user-a",
                thread_id="thread-1",
            )

            self.assertIn("remember this preference", result["answer"].lower())
            self.assertEqual(preferences.get("user-a"), ["I prefer concise answers"])
            self.assertEqual(retrieval_calls, [])


if __name__ == "__main__":
    unittest.main()

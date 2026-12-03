"""Offline end-to-end checks for Qdrant, persistent memory, and the LangGraph loop."""
from __future__ import annotations

import hashlib
import math
import tempfile
import unittest
from uuid import uuid4
from pathlib import Path
from types import SimpleNamespace

from memory import DualLayerMemory, SQLiteConversationBuffer
from orchestration import answer_question
from vector_store import QdrantLongTermMemory, QdrantVectorStore, stable_chunk_id


class LocalTestEmbeddings:
    """Deterministic token hashing for tests only; not production embeddings."""
    dimensions = 256

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        vector = [0.0] * self.dimensions
        for token in text.lower().split():
            digest = hashlib.sha256(token.encode()).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            vector[index] += 1.0
        norm = math.sqrt(sum(x * x for x in vector)) or 1.0
        return [x / norm for x in vector]


class FakeStructuredModel:
    def __init__(self, schema):
        self.schema = schema

    def invoke(self, _prompt):
        if self.schema.__name__ == "TaskPlan":
            from orchestration import RetrievalTask
            return self.schema(tasks=[RetrievalTask(question="Project X risk", query="Project X risks")])
        return self.schema(relevant=True, sufficient=True, missing="")


class FakeLLM:
    def with_structured_output(self, schema, **_kwargs):
        return FakeStructuredModel(schema)

    def invoke(self, prompt):
        if "Project X" in prompt:
            return SimpleNamespace(content="The documented risk is supplier delays.")
        return SimpleNamespace(content="Grounded response.")


class RuntimeIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.path = str(Path(self.tempdir.name) / "qdrant")
        self.store = QdrantVectorStore(LocalTestEmbeddings(), path=self.path)

    def tearDown(self):
        self.store.client.close()
        self.tempdir.cleanup()

    def test_qdrant_upsert_search_and_principal_isolation(self):
        text = "Project X risks include supplier delays and late delivery."
        self.store.upsert_texts(
            [text],
            metadatas=[{"principal_id": "team-a", "source_id": "notion-page-1", "title": "Risks", "url": "https://notion.test/risk"}],
            ids=[stable_chunk_id("notion-page-1", 0, text)],
        )
        self.assertEqual(len(self.store.search("Project X supplier risks", principal_id="team-a")), 1)
        self.assertEqual(self.store.search("Project X supplier risks", principal_id="team-b"), [])

    def test_persistent_sqlite_buffer_and_vector_memory(self):
        buffer_path = str(Path(self.tempdir.name) / "conversation.sqlite3")
        buffer = SQLiteConversationBuffer(buffer_path)
        memory = DualLayerMemory(QdrantLongTermMemory(self.store), buffer=buffer)
        memory.remember(
            "What is the risk?", "Supplier delays.",
            principal_id="team-a", thread_id="thread-1",
            source_refs=[{"title": "Risks", "url": "https://notion.test/risk", "document_id": "notion-page-1"}],
        )
        restarted_buffer = SQLiteConversationBuffer(buffer_path)
        self.assertEqual(restarted_buffer.get("team-a", "thread-1")[0]["assistant"], "Supplier delays.")
        recalled = QdrantLongTermMemory(self.store).search("risk supplier", principal_id="team-a")
        self.assertTrue(recalled)
        self.assertEqual(recalled[0]["metadata"]["source_refs"][0]["document_id"], "notion-page-1")

    def test_legacy_ungrounded_memory_is_not_recalled_as_source(self):
        self.store.upsert_texts(
            ["I couldn't find information about Project X risks."],
            metadatas=[{"principal_id": "team-a", "source_refs": [], "thread_id": "old-thread"}],
            ids=[str(uuid4())],
            collection=self.store.memory_collection,
        )
        self.assertEqual(QdrantLongTermMemory(self.store).search("Acme Project Plan risks", principal_id="team-a"), [])

    def test_recalled_memory_is_context_not_evidence(self):
        class MemoryWithOldAnswer:
            def __init__(self):
                self.remember_calls = []

            def load(self, _question, *, principal_id, thread_id):
                return {
                    "recent_turns": [],
                    "long_term_hits": [{
                        "id": "old-answer",
                        "text": "Assistant answered: no information about Project X risks.",
                        "metadata": {"source_refs": [{"title": "Old", "url": "https://old.test"}]},
                    }],
                }

            def remember(self, *args, **kwargs):
                self.remember_calls.append(kwargs)

        memory = MemoryWithOldAnswer()
        result = answer_question(
            FakeLLM(), lambda _query, *, principal_id: [],
            "What risks are listed on Acme Project Plan?",
            memory=memory, principal_id="team-a", thread_id="thread-acme", max_rounds=1,
        )
        self.assertEqual(result["evidence"], [])
        self.assertNotIn("Project X", result["answer"])
        self.assertNotIn("https://old.test", result["answer"])
        self.assertTrue(memory.remember_calls)
        self.assertTrue(all(call.get("store_long_term") is False for call in memory.remember_calls))

    def test_langgraph_synthesizes_and_appends_source_citation(self):
        text = "Project X risks include supplier delays and late delivery."
        self.store.upsert_texts(
            [text],
            metadatas=[{"principal_id": "team-a", "source_id": "notion-page-1", "title": "Risks", "url": "https://notion.test/risk"}],
            ids=[stable_chunk_id("notion-page-1", 0, text)],
        )
        result = answer_question(
            FakeLLM(),
            lambda query, *, principal_id: self.store.search(query, principal_id=principal_id),
            "What are the main risks in Project X?",
            principal_id="team-a",
            thread_id="thread-graph",
        )
        self.assertIn("supplier delays", result["answer"])
        self.assertIn("https://notion.test/risk", result["answer"])
        self.assertTrue(any(event.get("stage") == "assess" for event in result["decision_trace"]))


if __name__ == "__main__":
    unittest.main()

"""Offline checks that sync only embeds changed source documents."""
import os
import tempfile
import unittest
from unittest.mock import patch

import sync_notion
from notion_connector import VectorDocument


class FakeVectorStore:
    points = {}
    upserts = 0

    def __init__(self, *_args, **_kwargs):
        pass

    def delete_source(self, source_id, *, principal_id):
        self.points.pop((principal_id, source_id), None)

    def upsert_texts(self, texts, *, metadatas, ids):
        type(self).upserts += 1
        for text, metadata in zip(texts, metadatas):
            self.points[(metadata["principal_id"], metadata["source_id"])] = text


class FakeNotionConnector:
    documents = []

    def __init__(self, token=None):
        pass

    def fetch_documents(self):
        return list(self.documents)


def document(source_id: str, text: str) -> VectorDocument:
    return VectorDocument(
        id=f"notion:{source_id}",
        text=text,
        metadata={"source_id": source_id, "title": source_id, "url": f"https://notion.test/{source_id}"},
    )


class IncrementalSyncTests(unittest.TestCase):
    def setUp(self):
        FakeVectorStore.points = {}
        FakeVectorStore.upserts = 0
        self.tempdir = tempfile.TemporaryDirectory()
        self.patches = [
            patch.object(sync_notion, "NotionConnector", FakeNotionConnector),
            patch.object(sync_notion, "QdrantVectorStore", FakeVectorStore),
            patch.dict(os.environ, {"JIRA_BASE_URL": "", "JIRA_EMAIL": "", "JIRA_API_TOKEN": "", "JIRA_JQL": ""}),
        ]
        for item in self.patches:
            item.start()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.tempdir.cleanup()

    def test_unchanged_changed_and_removed_sources(self):
        FakeNotionConnector.documents = [document("page-1", "Risk A")]
        first = sync_notion.sync(principal_id="team", qdrant_path=self.tempdir.name)
        self.assertEqual(first["updated_pages"], 1)
        self.assertEqual(FakeVectorStore.upserts, 1)

        second = sync_notion.sync(principal_id="team", qdrant_path=self.tempdir.name)
        self.assertEqual(second["unchanged_pages"], 1)
        self.assertEqual(FakeVectorStore.upserts, 1)

        FakeNotionConnector.documents = [document("page-1", "Risk A updated")]
        third = sync_notion.sync(principal_id="team", qdrant_path=self.tempdir.name)
        self.assertEqual(third["updated_pages"], 1)
        self.assertEqual(FakeVectorStore.upserts, 2)

        FakeNotionConnector.documents = []
        fourth = sync_notion.sync(principal_id="team", qdrant_path=self.tempdir.name)
        self.assertEqual(fourth["removed_pages"], 1)
        self.assertNotIn(("team", "page-1"), FakeVectorStore.points)


if __name__ == "__main__":
    unittest.main()

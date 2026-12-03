"""Backfill/reconcile Notion pages into local persistent Qdrant."""
from __future__ import annotations

import os
import hashlib
import sqlite3
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

from notion_connector import NotionConnector
from vector_store import OllamaEmbeddingAdapter, QdrantVectorStore, chunk_text, stable_chunk_id

load_dotenv()


def sync(*, principal_id: str, qdrant_path: str, notion_token: str | None = None) -> dict[str, int | list[str]]:
    if not principal_id:
        raise ValueError("RAG_PRINCIPAL_ID must identify the workspace/user security boundary")
    connector = NotionConnector(token=notion_token)
    documents = connector.fetch_documents()
    jira_settings = [os.environ.get(name) for name in ("JIRA_BASE_URL", "JIRA_EMAIL", "JIRA_API_TOKEN", "JIRA_JQL")]
    if any(jira_settings) and not all(jira_settings):
        raise ValueError("To enable Jira sync, set all of JIRA_BASE_URL, JIRA_EMAIL, JIRA_API_TOKEN, and JIRA_JQL")
    if all(jira_settings):
        from jira_connector import JiraConnector

        documents.extend(JiraConnector().fetch_documents())
    store = QdrantVectorStore(
        OllamaEmbeddingAdapter(
            model=os.environ.get("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
            base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
        ),
        path=qdrant_path,
    )

    manifest_path = Path(qdrant_path) / "sync_manifest.sqlite3"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(manifest_path)
    try:
        connection.execute("CREATE TABLE IF NOT EXISTS indexed_sources (principal_id TEXT NOT NULL, source_id TEXT NOT NULL, content_hash TEXT NOT NULL DEFAULT '', PRIMARY KEY (principal_id, source_id))")
        columns = {row[1] for row in connection.execute("PRAGMA table_info(indexed_sources)")}
        if "content_hash" not in columns:
            connection.execute("ALTER TABLE indexed_sources ADD COLUMN content_hash TEXT NOT NULL DEFAULT ''")
        old_hashes = {
            source_id: content_hash
            for source_id, content_hash in connection.execute(
                "SELECT source_id, content_hash FROM indexed_sources WHERE principal_id = ?", (principal_id,)
            )
        }
        old_ids = set(old_hashes)
        current_ids: set[str] = set()
        chunk_count = 0
        updated_pages = 0
        unchanged_pages = 0
        indexed_sources: list[str] = []
        unchanged_sources: list[str] = []
        for document in documents:
            source_id = str(document.metadata["source_id"])
            current_ids.add(source_id)
            content_hash = hashlib.sha256(document.text.encode("utf-8")).hexdigest()
            if old_hashes.get(source_id) == content_hash and store.source_exists(
                source_id, principal_id=principal_id
            ):
                unchanged_pages += 1
                unchanged_sources.append(str(document.metadata.get("title") or source_id))
                continue
            store.delete_source(source_id, principal_id=principal_id)
            pieces = chunk_text(document.text)
            metadatas = []
            point_ids = []
            for index, piece in enumerate(pieces):
                metadatas.append({**document.metadata, "principal_id": principal_id, "chunk_index": index})
                point_ids.append(stable_chunk_id(source_id, index, piece))
            store.upsert_texts(pieces, metadatas=metadatas, ids=point_ids)
            if pieces and not store.source_exists(source_id, principal_id=principal_id):
                raise RuntimeError(
                    f"Index verification failed for {document.metadata.get('title') or source_id} "
                    f"({source_id}); no vector was found after upsert."
                )
            chunk_count += len(pieces)
            updated_pages += 1
            indexed_sources.append(str(document.metadata.get("title") or source_id))

        # Remove vectors for pages deleted or no longer accessible to this integration.
        stale_ids = old_ids - current_ids
        for source_id in stale_ids:
            store.delete_source(source_id, principal_id=principal_id)

        with connection:
            connection.execute("DELETE FROM indexed_sources WHERE principal_id = ?", (principal_id,))
            connection.executemany(
                "INSERT INTO indexed_sources (principal_id, source_id, content_hash) VALUES (?, ?, ?)",
                [
                    (principal_id, str(document.metadata["source_id"]), hashlib.sha256(document.text.encode("utf-8")).hexdigest())
                    for document in documents
                ],
            )
        persisted_ids = {
            str(source_id)
            for (source_id,) in connection.execute(
                "SELECT source_id FROM indexed_sources WHERE principal_id = ?", (principal_id,)
            )
        }
        if persisted_ids != current_ids:
            missing = sorted(current_ids - persisted_ids)
            extra = sorted(persisted_ids - current_ids)
            raise RuntimeError(
                f"Sync manifest verification failed (missing={missing}, extra={extra})."
            )

        # Close and reopen local Qdrant before reporting success. This checks
        # persistence across processes, not just visibility in the open client.
        store.client.close()
        verification_client = QdrantClient(path=qdrant_path)
        try:
            missing_vectors = []
            for source_id in sorted(current_ids):
                points, _ = verification_client.scroll(
                    collection_name=store.collection,
                    scroll_filter=models.Filter(must=[
                        models.FieldCondition(key="source_id", match=models.MatchValue(value=source_id)),
                        models.FieldCondition(key="principal_id", match=models.MatchValue(value=principal_id)),
                    ]),
                    limit=1,
                    with_payload=False,
                    with_vectors=False,
                )
                if not points:
                    missing_vectors.append(source_id)
        finally:
            verification_client.close()
        if missing_vectors:
            raise RuntimeError(
                "Qdrant persistence verification failed; missing source vectors: "
                + ", ".join(missing_vectors)
            )
        return {
            "pages": len(documents),
            "chunks": chunk_count,
            "updated_pages": updated_pages,
            "unchanged_pages": unchanged_pages,
            "removed_pages": len(stale_ids),
            "indexed_sources": indexed_sources,
            "unchanged_sources": unchanged_sources,
        }
    finally:
        connection.close()


if __name__ == "__main__":
    stats = sync(
        principal_id=os.environ.get("RAG_PRINCIPAL_ID", ""),
        qdrant_path=os.environ.get("QDRANT_LOCAL_PATH", "./data/qdrant"),
    )
    print(f"Index path: {Path(os.environ.get('QDRANT_LOCAL_PATH', './data/qdrant')).resolve()}")
    print(f"Persistence verification passed for {stats['pages']} sources.")
    print(
        f"Data sync complete: {stats['pages']} documents, {stats['chunks']} chunks indexed, "
        f"{stats['updated_pages']} updated, {stats['unchanged_pages']} unchanged, "
        f"{stats['removed_pages']} removed"
    )
    for title in stats["indexed_sources"]:
        print(f"Indexed and verified: {title}")
    for title in stats["unchanged_sources"]:
        print(f"Already indexed: {title}")

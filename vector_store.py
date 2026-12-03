"""Persistent local Qdrant vector store with Ollama embeddings."""
from __future__ import annotations

import hashlib
import os
import uuid
from typing import Any, Protocol

from qdrant_client import QdrantClient, models


class Embeddings(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class OllamaEmbeddingAdapter:
    """Run an embedding model locally through the Ollama service."""

    def __init__(self, model: str = "nomic-embed-text", *, base_url: str | None = None) -> None:
        from langchain_ollama import OllamaEmbeddings

        self.client = OllamaEmbeddings(model=model, base_url=base_url)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.client.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.client.embed_query(text)


class QdrantVectorStore:
    """Use Qdrant local persistence for chunks and long-term conversation memory."""

    def __init__(
        self,
        embeddings: Embeddings,
        *,
        path: str | None = None,
        collection: str = "notion_chunks",
        memory_collection: str = "agent_memory",
    ) -> None:
        self.embeddings = embeddings
        self.path = path or os.environ.get("QDRANT_LOCAL_PATH", "./data/qdrant")
        self.collection = collection
        self.memory_collection = memory_collection
        os.makedirs(self.path, exist_ok=True)
        self.client = QdrantClient(path=self.path)
        probe = self.embeddings.embed_query("vector dimension probe")
        self.dimension = len(probe)
        if not self.dimension:
            raise ValueError("Embedding provider returned an empty vector")
        self._ensure_collection(self.collection)
        self._ensure_collection(self.memory_collection)

    def _ensure_collection(self, name: str) -> None:
        if not self.client.collection_exists(name):
            self.client.create_collection(
                collection_name=name,
                vectors_config=models.VectorParams(size=self.dimension, distance=models.Distance.COSINE),
            )
        else:
            info = self.client.get_collection(name)
            size = info.config.params.vectors.size
            if size != self.dimension:
                raise ValueError(
                    f"Collection {name!r} has vector size {size}, but embedding size is {self.dimension}. "
                    "Choose a fresh collection/path or use the same embedding model as the existing index."
                )

    def upsert_texts(
        self,
        texts: list[str],
        *,
        metadatas: list[dict[str, Any]],
        ids: list[str],
        collection: str | None = None,
    ) -> None:
        if not (len(texts) == len(metadatas) == len(ids)):
            raise ValueError("texts, metadatas, and ids must have equal lengths")
        if not texts:
            return
        vectors = self.embeddings.embed_documents(texts)
        points = [
            models.PointStruct(
                id=point_id,
                vector=vector,
                payload={**metadata, "text": text},
            )
            for text, metadata, point_id, vector in zip(texts, metadatas, ids, vectors)
        ]
        self.client.upsert(collection_name=collection or self.collection, points=points, wait=True)

    def delete_source(self, source_id: str, *, principal_id: str) -> None:
        self.client.delete(
            collection_name=self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(must=[
                    models.FieldCondition(key="source_id", match=models.MatchValue(value=source_id)),
                    models.FieldCondition(key="principal_id", match=models.MatchValue(value=principal_id)),
                ])
            ),
            wait=True,
        )

    def source_exists(self, source_id: str, *, principal_id: str) -> bool:
        """Check the persisted index before trusting the sync manifest."""
        points, _ = self.client.scroll(
            collection_name=self.collection,
            scroll_filter=models.Filter(must=[
                models.FieldCondition(key="source_id", match=models.MatchValue(value=source_id)),
                models.FieldCondition(key="principal_id", match=models.MatchValue(value=principal_id)),
            ]),
            limit=1,
            with_payload=False,
            with_vectors=False,
        )
        return bool(points)

    def search(
        self,
        query: str,
        *,
        principal_id: str,
        k: int = 6,
        collection: str | None = None,
    ) -> list[dict[str, Any]]:
        if not principal_id:
            raise ValueError("principal_id is required to prevent cross-tenant retrieval")
        vector = self.embeddings.embed_query(query)
        hits = self.client.query_points(
            collection_name=collection or self.collection,
            query=vector,
            query_filter=models.Filter(must=[
                models.FieldCondition(key="principal_id", match=models.MatchValue(value=principal_id)),
            ]),
            limit=k,
            with_payload=True,
        ).points
        results = []
        for point in hits:
            payload = dict(point.payload or {})
            # Defense in depth if a backend's filter behavior is misconfigured.
            if payload.get("principal_id") != principal_id:
                continue
            if collection == self.memory_collection and not payload.get("source_refs"):
                # Ignore ungrounded historical answers/recovery messages.
                continue
            text = payload.pop("text", "")
            results.append({"id": str(point.id), "text": text, "metadata": payload, "score": point.score})
        return results


class QdrantLongTermMemory:
    """LongTermStore implementation sharing the same embedded Qdrant client."""

    def __init__(self, store: QdrantVectorStore, *, k: int = 4) -> None:
        self.store = store
        self.k = k

    def search(self, query: str, *, principal_id: str, k: int | None = None) -> list[dict[str, Any]]:
        return self.store.search(
            query,
            principal_id=principal_id,
            k=k or self.k,
            collection=self.store.memory_collection,
        )

    def add(self, text: str, *, principal_id: str, metadata: dict[str, Any]) -> str:
        memory_id = str(uuid.uuid4())
        self.store.upsert_texts(
            [text],
            metadatas=[{**metadata, "principal_id": principal_id, "source": "conversation_memory", "source_id": memory_id}],
            ids=[memory_id],
            collection=self.store.memory_collection,
        )
        return memory_id


def chunk_text(text: str, *, max_chars: int = 1400, overlap: int = 180) -> list[str]:
    """Paragraph-aware character chunker; approximate token bounds for English text."""
    if max_chars <= overlap or overlap < 0:
        raise ValueError("max_chars must be greater than nonnegative overlap")
    normalized = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(start + max_chars, len(normalized))
        if end < len(normalized):
            boundary = normalized.rfind("\n", start + max_chars // 2, end)
            if boundary > start:
                end = boundary
        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(normalized):
            break
        start = max(end - overlap, start + 1)
    return chunks


def stable_chunk_id(source_id: str, chunk_index: int, text: str) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"notion:{source_id}:{chunk_index}:{digest}"))

"""Build the runnable local RAG system for CLI, evaluation, or an API server."""
from __future__ import annotations

import os
import re

from dotenv import load_dotenv
from langchain_ollama import ChatOllama

from memory import DualLayerMemory, SQLiteConversationBuffer, SQLitePreferenceStore
from vector_store import OllamaEmbeddingAdapter, QdrantLongTermMemory, QdrantVectorStore

load_dotenv()


def build_system() -> dict:
    """Create local Ollama models, persistent vector index, retriever, and memory."""
    base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    llm = ChatOllama(
        model=os.environ.get("OLLAMA_CHAT_MODEL", "qwen2.5:1.5b-instruct"),
        base_url=base_url,
        temperature=0,
        num_predict=int(os.environ.get("OLLAMA_NUM_PREDICT", "700")),
    )
    embeddings = OllamaEmbeddingAdapter(
        model=os.environ.get("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
        base_url=base_url,
    )
    store = QdrantVectorStore(
        embeddings,
        path=os.environ.get("QDRANT_LOCAL_PATH", "./data/qdrant"),
    )

    def retriever(query: str, *, principal_id: str) -> list[dict]:
        hits = store.search(query, principal_id=principal_id, k=int(os.environ.get("RAG_TOP_K", "8")))
        # Jira issue facts such as status change frequently. For Jira-specific
        # questions, retrieve the configured issues live as well as searching
        # the vector index, so stale/missing Jira vectors cannot be mistaken
        # for current issue state.
        if (
            "jira" in query.casefold()
            or re.search(r"\b[A-Z][A-Z0-9]+-\d+\b", query, re.IGNORECASE)
            or re.search(r"\btask\s*\d+\b", query, re.IGNORECASE)
        ):
            try:
                from jira_connector import JiraConnector

                jira_docs = JiraConnector().fetch_documents()
            except (ValueError, RuntimeError):
                jira_docs = []
            existing_source_ids = {
                str(hit.get("metadata", {}).get("source_id", ""))
                for hit in hits
            }
            for doc in jira_docs:
                source_id = str(doc.metadata.get("source_id", ""))
                if source_id and source_id not in existing_source_ids:
                    hits.append({
                        "id": source_id,
                        "text": doc.text,
                        "metadata": doc.metadata,
                        "score": 1.0,
                    })
                    existing_source_ids.add(source_id)
        return hits

    conversation_db = os.environ.get("CONVERSATION_DB_PATH", "./data/conversations.sqlite3")
    memory = DualLayerMemory(
        QdrantLongTermMemory(store),
        buffer=SQLiteConversationBuffer(conversation_db, max_turns=8),
        preference_store=SQLitePreferenceStore(conversation_db, max_preferences=20),
    )
    return {"llm": llm, "retriever": retriever, "memory": memory, "vector_store": store}

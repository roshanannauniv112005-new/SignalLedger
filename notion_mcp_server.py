"""MCP tools for searching and syncing the local Notion-backed RAG index.

Run over MCP stdio from a compatible host. Secrets stay in the local .env file;
never print diagnostics to stdout because stdout carries the MCP protocol.
"""
from __future__ import annotations

import os
from uuid import uuid4

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

from notion_connector import NotionConnector
from jira_connector import JiraConnector
from sync_notion import sync


load_dotenv()
mcp = FastMCP("notion-agentic-rag")


@mcp.tool()
def search_notion_pages(query: str, limit: int = 5) -> list[dict[str, str]]:
    """Search Notion pages shared with this integration and return source text."""
    safe_limit = max(1, min(int(limit), 10))
    documents = NotionConnector().fetch_documents(query=query)
    return [
        {
            "title": str(document.metadata.get("title", "Untitled")),
            "url": str(document.metadata.get("url", "")),
            "document_id": str(document.metadata.get("source_id", document.id)),
            "text": document.text[:12000],
        }
        for document in documents[:safe_limit]
    ]


@mcp.tool()
def search_jira_issues(jql: str, limit: int = 10) -> list[dict[str, str]]:
    """Search Jira issues using a JQL query and return issue text with links."""
    safe_limit = max(1, min(int(limit), 50))
    documents = JiraConnector(jql=jql).fetch_documents(max_issues=safe_limit)
    return [
        {
            "title": str(document.metadata.get("title", "Untitled issue")),
            "url": str(document.metadata.get("url", "")),
            "document_id": str(document.metadata.get("source_id", document.id)),
            "text": document.text[:12000],
        }
        for document in documents[:safe_limit]
    ]


@mcp.tool()
def sync_connected_sources() -> dict[str, int]:
    """Fetch configured Notion/Jira records and incrementally update local Qdrant."""
    principal_id = os.environ.get("RAG_PRINCIPAL_ID", "")
    if not principal_id:
        raise ValueError("Set RAG_PRINCIPAL_ID in .env before syncing")
    return sync(
        principal_id=principal_id,
        qdrant_path=os.environ.get("QDRANT_LOCAL_PATH", "./data/qdrant"),
    )


@mcp.tool()
def ask_project_knowledge(question: str, conversation_id: str = "") -> dict[str, str]:
    """Ask the cited Agentic RAG system; reuse conversation_id to load its memory."""
    from app_factory import build_system
    from orchestration import answer_question

    principal_id = os.environ.get("RAG_PRINCIPAL_ID", "")
    if not principal_id:
        raise ValueError("Set RAG_PRINCIPAL_ID in .env before asking questions")
    thread_id = conversation_id.strip() or str(uuid4())
    system = build_system()
    result = answer_question(
        llm=system["llm"],
        retriever=system["retriever"],
        memory=system["memory"],
        question=question,
        principal_id=principal_id,
        thread_id=thread_id,
    )
    return {"answer": result["answer"], "conversation_id": thread_id}


if __name__ == "__main__":
    mcp.run(transport="stdio")

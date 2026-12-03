"""Read Notion pages and normalize them into vector-store-ready documents.

The integration must be shared with the pages/data sources it should index.
No Notion SDK is required; this module uses Python's standard library.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Iterator
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


API_BASE = "https://api.notion.com/v1"
NOTION_VERSION = "2026-03-11"


@dataclass
class VectorDocument:
    """Portable document record; map `text` to embedding input and metadata to payload."""

    id: str
    text: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class NotionAPIError(RuntimeError):
    pass


class NotionConnector:
    def __init__(self, token: str | None = None, *, max_retries: int = 4) -> None:
        self.token = token or os.environ.get("NOTION_API_KEY")
        if not self.token:
            raise ValueError("Set NOTION_API_KEY or pass token=...")
        self.max_retries = max_retries

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = json.dumps(body).encode() if body is not None else None
        req = Request(
            API_BASE + path,
            data=payload,
            method=method,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Notion-Version": NOTION_VERSION,
                "Content-Type": "application/json",
            },
        )
        for attempt in range(self.max_retries + 1):
            try:
                with urlopen(req, timeout=30) as response:
                    return json.loads(response.read())
            except HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")
                if exc.code == 429 or 500 <= exc.code < 600:
                    if attempt < self.max_retries:
                        delay = float(exc.headers.get("Retry-After", min(2**attempt, 30)))
                        time.sleep(delay)
                        continue
                raise NotionAPIError(f"Notion API returned HTTP {exc.code}: {detail}") from exc
            except (URLError, TimeoutError) as exc:
                if attempt < self.max_retries:
                    time.sleep(min(2**attempt, 30))
                    continue
                raise NotionAPIError(f"Could not reach Notion API: {exc}") from exc
        raise AssertionError("unreachable")

    def _paginate(
        self,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        method: str = "POST",
    ) -> Iterator[dict[str, Any]]:
        cursor = None
        while True:
            query = dict(body or {})
            query["page_size"] = 100
            if cursor:
                query["start_cursor"] = cursor
            request_path = f"{path}?{urlencode(query)}" if method == "GET" else path
            page = self._request(method, request_path, query if method == "POST" else None)
            yield from page.get("results", [])
            if not page.get("has_more"):
                break
            cursor = page.get("next_cursor")
            if not cursor:
                break

    def search_pages(self, query: str | None = None) -> Iterator[dict[str, Any]]:
        """Yield pages visible to the integration. Notion search is not a full-text crawl."""
        body: dict[str, Any] = {"filter": {"property": "object", "value": "page"}}
        if query:
            body["query"] = query
        return self._paginate("/search", body)

    def _blocks(self, block_id: str) -> Iterator[dict[str, Any]]:
        path = f"/blocks/{quote(block_id, safe='')}/children"
        return self._paginate(path, method="GET")

    def _page_text(self, page: dict[str, Any]) -> str:
        lines: list[str] = []

        def visit(blocks: Iterator[dict[str, Any]], depth: int = 0) -> None:
            for block in blocks:
                kind = block.get("type", "")
                value = block.get(kind, {})
                rich = value.get("rich_text", [])
                text = "".join(part.get("plain_text", "") for part in rich)
                if kind == "child_page":
                    text = value.get("title", text)
                if kind == "child_database":
                    text = value.get("title", text)
                if text:
                    prefix = "# " if kind.startswith("heading_") else "- " if kind in {"bulleted_list_item", "to_do"} else ""
                    if kind == "numbered_list_item":
                        prefix = "1. "
                    lines.append("  " * depth + prefix + text)
                if block.get("has_children"):
                    visit(self._blocks(block["id"]), depth + 1)

        visit(self._blocks(page["id"]))
        return "\n".join(lines).strip()

    @staticmethod
    def _title(page: dict[str, Any]) -> str:
        for prop in page.get("properties", {}).values():
            if prop.get("type") == "title":
                return "".join(x.get("plain_text", "") for x in prop.get("title", []))
        return "Untitled"

    def fetch_documents(self, query: str | None = None) -> list[VectorDocument]:
        """Fetch matching pages and emit deterministic IDs plus filterable source metadata."""
        documents = []
        now = datetime.now(timezone.utc).isoformat()
        for page in self.search_pages(query):
            title = self._title(page)
            content = self._page_text(page)
            text = f"{title}\n\n{content}".strip()
            if not text:
                continue
            documents.append(VectorDocument(
                id=f"notion:{page['id']}",
                text=text,
                metadata={
                    "source": "notion",
                    "source_id": page["id"],
                    "title": title,
                    "url": page.get("url"),
                    "created_time": page.get("created_time"),
                    "last_edited_time": page.get("last_edited_time"),
                    "indexed_at": now,
                    "object": "page",
                },
            ))
        return documents


if __name__ == "__main__":
    # Example: NOTION_API_KEY=secret_... python notion_connector.py
    docs = NotionConnector().fetch_documents()
    print(json.dumps([doc.to_dict() for doc in docs], indent=2, ensure_ascii=False))

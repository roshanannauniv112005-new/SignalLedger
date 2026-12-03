"""Optional Jira Cloud connector using the official REST API and stdlib only."""
from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass
from typing import Any, Iterator
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from notion_connector import VectorDocument


@dataclass
class JiraConnector:
    """Fetch issues visible to a Jira account, scoped by explicit JQL."""

    base_url: str | None = None
    email: str | None = None
    api_token: str | None = None
    jql: str | None = None
    timeout: int = 30

    def __post_init__(self) -> None:
        self.base_url = (self.base_url or os.environ.get("JIRA_BASE_URL", "")).rstrip("/")
        self.email = self.email or os.environ.get("JIRA_EMAIL")
        self.api_token = self.api_token or os.environ.get("JIRA_API_TOKEN")
        self.jql = self.jql or os.environ.get("JIRA_JQL")
        if not all((self.base_url, self.email, self.api_token, self.jql)):
            raise ValueError("Set JIRA_BASE_URL, JIRA_EMAIL, JIRA_API_TOKEN, and JIRA_JQL to enable Jira")
        if urlparse(self.base_url).scheme != "https":
            raise ValueError("JIRA_BASE_URL must use HTTPS")

    def _headers(self) -> dict[str, str]:
        token = base64.b64encode(f"{self.email}:{self.api_token}".encode()).decode()
        return {
            "Authorization": f"Basic {token}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }

    def _search_page(self, next_page_token: str | None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "jql": self.jql,
            "maxResults": 100,
            "fields": ["project", "summary", "description", "status", "assignee", "reporter", "issuetype", "created", "updated", "priority", "parent"],
        }
        if next_page_token:
            payload["nextPageToken"] = next_page_token
        request = Request(
            f"{self.base_url}/rest/api/3/search/jql",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers=self._headers(),
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read())
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            raise RuntimeError(f"Jira API returned HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(f"Could not reach Jira: {exc}") from exc

    def _issues(self, max_issues: int | None = None) -> Iterator[dict[str, Any]]:
        token = None
        yielded = 0
        while True:
            page = self._search_page(token)
            for issue in page.get("issues", []):
                yield issue
                yielded += 1
                if max_issues is not None and yielded >= max_issues:
                    return
            if page.get("isLast", True):
                break
            next_token = page.get("nextPageToken")
            if not next_token or next_token == token:
                break
            token = next_token

    @staticmethod
    def _flatten(value: Any) -> str:
        """Flatten Jira rich text (ADF) into readable text."""
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            return " ".join(part for part in (JiraConnector._flatten(item) for item in value) if part)
        if isinstance(value, dict):
            if value.get("type") == "text":
                return str(value.get("text", ""))
            if "content" in value:
                return JiraConnector._flatten(value["content"])
            if "text" in value:
                return JiraConnector._flatten(value["text"])
            return ""
        return ""

    @staticmethod
    def _name(value: Any) -> str:
        if isinstance(value, dict):
            return str(value.get("displayName") or value.get("name") or "")
        return ""

    def fetch_documents(self, *, max_issues: int | None = None) -> list[VectorDocument]:
        documents = []
        for issue in self._issues(max_issues=max_issues):
            key = str(issue.get("key", ""))
            fields = issue.get("fields", {})
            if not key:
                continue
            project = fields.get("project", {}) or {}
            title = f"{key}: {fields.get('summary') or 'Untitled issue'}"
            lines = [
                title,
                f"Project: {project.get('name') or project.get('key') or ''}",
                f"Issue type: {self._name(fields.get('issuetype'))}",
                f"Status: {self._name(fields.get('status'))}",
                f"Priority: {self._name(fields.get('priority'))}",
                f"Assignee: {self._name(fields.get('assignee'))}",
                f"Reporter: {self._name(fields.get('reporter'))}",
                f"Created: {fields.get('created') or ''}",
                f"Updated: {fields.get('updated') or ''}",
                f"Parent: {(fields.get('parent') or {}).get('key', '')}",
                f"Description: {self._flatten(fields.get('description'))}",
            ]
            base = self.base_url or ""
            documents.append(VectorDocument(
                id=f"jira:{key}",
                text="\n".join(line for line in lines if not line.endswith(": ")).strip(),
                metadata={
                    "source": "jira",
                    "source_id": f"jira:{key}",
                    "issue_key": key,
                    "title": title,
                    "url": f"{base}/browse/{key}",
                    "updated_at": fields.get("updated"),
                    "object": "issue",
                },
            ))
        return documents

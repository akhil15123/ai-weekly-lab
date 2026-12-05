"""Minimal Paperclip REST client (stdlib only).

Covers the calls a worker agent needs during one heartbeat: read the task,
claim it, read the thread, and hand it on with a comment.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any


class PaperclipError(RuntimeError):
    def __init__(self, status: int, body: str):
        super().__init__(f"Paperclip API returned {status}: {body[:300]}")
        self.status = status
        self.body = body


class Conflict(PaperclipError):
    """Another agent owns the task. Paperclip's rule: never retry a 409."""


class PaperclipClient:
    def __init__(self, api_url: str, api_key: str, run_id: str | None = None, timeout: float = 30.0):
        self.api_url = api_url.rstrip("/")
        self.api_key = api_key
        self.run_id = run_id
        self.timeout = timeout

    def _request(self, method: str, path: str, body: dict | None = None) -> Any:
        headers = {"Authorization": f"Bearer {self.api_key}", "Accept": "application/json"}
        if self.run_id:
            headers["X-Paperclip-Run-Id"] = self.run_id
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(f"{self.api_url}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode()
        except urllib.error.HTTPError as exc:
            text = exc.read().decode(errors="replace")
            cls = Conflict if exc.code == 409 else PaperclipError
            raise cls(exc.code, text) from None
        return json.loads(raw) if raw else None

    # -- issues -----------------------------------------------------------
    def get_issue(self, issue_id: str) -> dict:
        return self._request("GET", f"/api/issues/{issue_id}")

    def list_comments(self, issue_id: str) -> list[dict]:
        out = self._request("GET", f"/api/issues/{issue_id}/comments")
        return out if isinstance(out, list) else out.get("comments", [])

    def checkout(self, issue_id: str, agent_id: str, expected_statuses: list[str]) -> dict:
        return self._request(
            "POST",
            f"/api/issues/{issue_id}/checkout",
            {"agentId": agent_id, "expectedStatuses": expected_statuses},
        )

    def update_issue(self, issue_id: str, **fields: Any) -> dict:
        return self._request("PATCH", f"/api/issues/{issue_id}", fields)

    def add_comment(self, issue_id: str, body: str) -> dict:
        return self._request("POST", f"/api/issues/{issue_id}/comments", {"body": body})

    def create_issue(self, company_id: str, **fields: Any) -> dict:
        return self._request("POST", f"/api/companies/{company_id}/issues", fields)

    def list_children(self, company_id: str, parent_id: str) -> list[dict]:
        out = self._request("GET", f"/api/companies/{company_id}/issues?parentIds={parent_id}&view=rows")
        return out if isinstance(out, list) else out.get("issues", [])

    # -- agents -----------------------------------------------------------
    def list_agents(self, company_id: str) -> list[dict]:
        out = self._request("GET", f"/api/companies/{company_id}/agents")
        return out if isinstance(out, list) else out.get("agents", [])

    def create_agent(self, company_id: str, **spec: Any) -> dict:
        return self._request("POST", f"/api/companies/{company_id}/agents", spec)

    def report_cost(self, company_id: str, **event: Any) -> dict:
        return self._request("POST", f"/api/companies/{company_id}/cost-events", event)

    # -- documents --------------------------------------------------------
    def get_document(self, issue_id: str, key: str) -> dict | None:
        try:
            return self._request("GET", f"/api/issues/{issue_id}/documents/{key}")
        except PaperclipError as exc:
            if exc.status == 404:
                return None
            raise

    def put_document(self, issue_id: str, key: str, body: str, title: str | None = None) -> dict:
        """Create or update a markdown document, passing the current revision when one exists."""
        current = self.get_document(issue_id, key)
        payload: dict[str, Any] = {"title": title or key, "format": "markdown", "body": body}
        if current and current.get("latestRevisionId"):
            payload["baseRevisionId"] = current["latestRevisionId"]
        return self._request("PUT", f"/api/issues/{issue_id}/documents/{key}", payload)

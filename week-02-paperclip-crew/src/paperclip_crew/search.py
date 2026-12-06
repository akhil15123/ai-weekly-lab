"""Pluggable web search for the researcher.

A provider is anything with ``search(query, k) -> list[Passage]``. Built in:

- ``SearxngSearch``: a self-hosted SearXNG instance's JSON API. No API key,
  so it fits the crew's "runs on your own box" setup. Enable with
  ``CREW_SEARCH_URL=http://localhost:8888`` (the instance must allow
  ``format=json`` in its settings).

Search failures never fail a heartbeat: the researcher just works from what
it has and the failure is logged.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.parse
import urllib.request
from typing import Protocol

from .retrieval import Passage


class SearchProvider(Protocol):
    def search(self, query: str, k: int = 4) -> list[Passage]: ...


class SearxngSearch:
    def __init__(self, base_url: str, timeout: float = 15.0, max_snippet_chars: int = 600):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_snippet_chars = max_snippet_chars

    def search(self, query: str, k: int = 4) -> list[Passage]:
        qs = urllib.parse.urlencode({"q": query, "format": "json"})
        req = urllib.request.Request(f"{self.base_url}/search?{qs}", headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read())
        out, seen = [], set()
        for r in data.get("results", []):
            url = r.get("url")
            snippet = (r.get("content") or "").strip()
            if not url or not snippet or url in seen:
                continue
            seen.add(url)
            title = (r.get("title") or "").strip()
            text = f"{title}\n{snippet}"[: self.max_snippet_chars] if title else snippet[: self.max_snippet_chars]
            out.append(Passage(source="web", chunk=len(out), text=text, score=float(r.get("score") or 0), label=url))
            if len(out) >= k:
                break
        return out


def provider_from_env(env: dict | None = None) -> SearchProvider | None:
    env = os.environ if env is None else env
    url = env.get("CREW_SEARCH_URL")
    return SearxngSearch(url) if url else None


def safe_search(provider: SearchProvider | None, query: str, k: int) -> list[Passage]:
    if provider is None or k <= 0:
        return []
    try:
        return provider.search(query, k)
    except Exception as exc:  # noqa: BLE001 - search is best effort
        print(f"warning: web search failed: {exc}", file=sys.stderr)
        return []

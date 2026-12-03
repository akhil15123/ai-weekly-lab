"""Model backends.

``TemplateLLM`` is deterministic and offline so the crew and its tests run
without keys. ``OpenAICompatibleLLM`` talks to any chat-completions endpoint
(vLLM, Ollama, LM Studio, hosted providers) configured through env vars.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Usage:
    provider: str
    model: str
    input_tokens: int
    output_tokens: int


def estimate_tokens(text: str) -> int:
    """Rough token count (~4 chars per token) for backends that report none."""
    return max(1, (len(text) + 3) // 4) if text else 0


class LLM(Protocol):
    """``complete`` returns text and leaves token usage of that call on ``last_usage``."""

    last_usage: Usage | None

    def complete(self, system: str, user: str) -> str: ...


class TemplateLLM:
    """Offline stand-in that produces structured, role-shaped output.

    It keys off the role named in the system prompt so the full hand-off flow
    can be exercised end to end. ``reject_first`` makes the reviewer send the
    first draft back once, to test the revision loop.
    """

    def __init__(self, reject_first: bool = False):
        self.reject_first = reject_first
        self._reviews = 0
        self.last_usage: Usage | None = None

    @staticmethod
    def _topic(user: str) -> str:
        m = re.search(r"^Task: (.+)$", user, re.M)
        return m.group(1).strip() if m else "the task"

    def complete(self, system: str, user: str) -> str:
        out = self._complete(system, user)
        self.last_usage = Usage("local", "template", estimate_tokens(system + user), estimate_tokens(out))
        return out

    def _complete(self, system: str, user: str) -> str:
        topic = self._topic(user)
        if "ROLE: researcher" in system:
            return (
                f"## Research notes: {topic}\n"
                f"- Key question: what does a reader need to know about {topic}?\n"
                f"- Point 1: definition and scope of {topic}\n"
                f"- Point 2: one practical example\n"
                f"- Point 3: main trade-off or risk\n"
            )
        if "ROLE: writer" in system:
            revised = "Revised after review. " if "VERDICT: REVISE" in user else ""
            return (
                f"## Draft: {topic}\n\n{revised}{topic} is covered here in three parts: "
                f"what it is, an example, and the trade-off to watch. Sources are the research notes above."
            )
        if "ROLE: reviewer" in system:
            self._reviews += 1
            if self.reject_first and self._reviews == 1:
                return json.dumps({
                    "scores": {"accuracy": 4, "coverage": 3, "clarity": 4, "grounding": 4},
                    "feedback": {"coverage": "Needs a concrete example, not a placeholder."},
                })
            return json.dumps({"scores": {"accuracy": 4, "coverage": 4, "clarity": 5, "grounding": 4},
                               "feedback": {}})
        return "OK"


class OpenAICompatibleLLM:
    """Chat-completions client. Env: CREW_LLM_BASE_URL, CREW_LLM_MODEL, CREW_LLM_API_KEY."""

    def __init__(self, base_url: str | None = None, model: str | None = None, api_key: str | None = None,
                 timeout: float = 120.0):
        self.base_url = (base_url or os.environ["CREW_LLM_BASE_URL"]).rstrip("/")
        self.model = model or os.environ.get("CREW_LLM_MODEL", "default")
        self.api_key = api_key or os.environ.get("CREW_LLM_API_KEY", "")
        self.timeout = timeout
        self.provider = os.environ.get("CREW_LLM_PROVIDER", "openai_compatible")
        self.last_usage: Usage | None = None

    def complete(self, system: str, user: str) -> str:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0.2,
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read())
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        self.last_usage = Usage(
            self.provider,
            data.get("model", self.model),
            int(usage.get("prompt_tokens") or estimate_tokens(system + user)),
            int(usage.get("completion_tokens") or estimate_tokens(text)),
        )
        return text


def llm_from_env() -> LLM:
    return OpenAICompatibleLLM() if os.environ.get("CREW_LLM_BASE_URL") else TemplateLLM()

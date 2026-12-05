"""Create the crew's agents in a Paperclip company from the manifest.

    paperclip-crew bootstrap --company-id <id> [--api-url URL] [--manifest FILE] [--dry-run]

Idempotent: agents that already exist (same name or urlKey, case-insensitive)
are left alone, so it is safe to re-run after editing the manifest to add a
member. Local Paperclip treats unauthenticated requests as the board
operator; for a remote instance pass a board API key via PAPERCLIP_API_KEY.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from .client import PaperclipClient

DEFAULT_MANIFEST = Path(__file__).resolve().parents[2] / "company" / "crew-agents.json"


@dataclass
class BootstrapResult:
    created: list[dict]
    existing: list[dict]
    planned: list[dict]

    def env_hints(self) -> dict[str, str]:
        """CREW_<ROLE>_AGENT values that point the crew at the real agents."""
        hints = {}
        for agent in self.created + self.existing:
            key = (agent.get("name") or "").strip().lower()
            if key in {"researcher", "writer", "reviewer"}:
                hints[f"CREW_{key.upper()}_AGENT"] = agent.get("urlKey") or agent.get("id")
        return hints


def load_manifest(path: str | Path = DEFAULT_MANIFEST) -> list[dict]:
    data = json.loads(Path(path).read_text())
    agents = data["agents"]
    for a in agents:
        for k in ("name", "role", "adapterType", "adapterConfig"):
            if k not in a:
                raise ValueError(f"manifest agent {a.get('name', '?')!r} is missing {k!r}")
    return agents


def _keys(agent: dict) -> set[str]:
    return {str(agent.get(k, "")).strip().lower() for k in ("name", "urlKey") if agent.get(k)}


def bootstrap(client: PaperclipClient, company_id: str, manifest: list[dict], dry_run: bool = False) -> BootstrapResult:
    current = client.list_agents(company_id)
    taken = {}
    for a in current:
        for k in _keys(a):
            taken[k] = a
    created, existing, planned = [], [], []
    for spec in manifest:
        match = next((taken[k] for k in _keys(spec) if k in taken), None)
        if match:
            existing.append(match)
        elif dry_run:
            planned.append(spec)
        else:
            created.append(client.create_agent(company_id, **spec))
    return BootstrapResult(created, existing, planned)


def run(argv_args) -> int:
    client = PaperclipClient(argv_args.api_url, os.environ.get("PAPERCLIP_API_KEY", "local-board"))
    result = bootstrap(client, argv_args.company_id, load_manifest(argv_args.manifest), argv_args.dry_run)
    for a in result.existing:
        print(f"exists   {a.get('name')} ({a.get('id')})")
    for a in result.created:
        print(f"created  {a.get('name')} ({a.get('id')})")
    for a in result.planned:
        print(f"would create {a['name']} [{a['role']}, {a['adapterType']}]")
    hints = result.env_hints()
    if hints:
        print("\nPoint the crew at these agents:")
        for k, v in sorted(hints.items()):
            print(f"  export {k}={v}")
    return 0

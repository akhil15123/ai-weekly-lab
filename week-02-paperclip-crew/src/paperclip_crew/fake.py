"""An in-memory stand-in for the slice of the Paperclip API the crew uses.

It runs as a real local HTTP server, so tests and the demo exercise the
actual ``PaperclipClient`` over the wire. It also plays the scheduler: after
each update it reports which agent should wake next, like Paperclip waking
the new assignee.
"""

from __future__ import annotations

import itertools
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


# Mirrors AGENT_ROLES in Paperclip's packages/shared/src/constants.ts
AGENT_ROLES = {"ceo", "cto", "cmo", "cfo", "security", "engineer", "designer", "pm", "qa", "devops",
               "researcher", "general"}


class FakePaperclip:
    def __init__(self, agents: dict[str, str]):
        """``agents`` maps agent id -> shortname."""
        self.agents = agents
        self.by_short = {v: k for k, v in agents.items()}
        self.issues: dict[str, dict] = {}
        self.comments: dict[str, list[dict]] = {}
        self.documents: dict[tuple[str, str], dict] = {}
        self.cost_events: list[dict] = []
        self.company_agents: list[dict] = []
        self.requests: list[tuple[str, str, dict]] = []
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None

    # -- state helpers ----------------------------------------------------
    def create_issue(self, title: str, description: str = "", assignee: str | None = None,
                     parent_id: str | None = None) -> str:
        iid = f"issue-{next(self._ids)}"
        self.issues[iid] = {
            "id": iid, "title": title, "description": description, "status": "todo",
            "assigneeAgentId": self.by_short.get(assignee, assignee), "checkedOutBy": None,
            "parentId": parent_id,
        }
        self.comments[iid] = []
        return iid

    def assignee_short(self, iid: str) -> str | None:
        return self.agents.get(self.issues[iid]["assigneeAgentId"])

    # -- request handling -------------------------------------------------
    def handle(self, method: str, path: str, body: dict, headers: dict) -> tuple[int, object]:
        with self._lock:
            self.requests.append((method, path, body))
            if not headers.get("Authorization", "").startswith("Bearer "):
                return 401, {"error": "missing api key"}
            path, _, query = path.partition("?")
            parts = path.strip("/").split("/")  # api issues {id} [action]
            if parts[:2] == ["api", "companies"] and len(parts) == 4 and parts[3] == "agents":
                if method == "GET":
                    return 200, self.company_agents
                if method == "POST":
                    if body.get("role") not in AGENT_ROLES:
                        return 422, {"error": f"invalid role {body.get('role')!r}"}
                    agent = dict(body, id=f"agent-{next(self._ids)}", urlKey=body["name"].strip().lower())
                    self.company_agents.append(agent)
                    return 201, agent
            if parts[:2] == ["api", "companies"] and len(parts) == 4 and parts[3] == "cost-events":
                if method != "POST":
                    return 405, {"error": "method not allowed"}
                missing = [k for k in ("agentId", "occurredAt") if k not in body]
                if missing:
                    return 400, {"error": f"missing {missing}"}
                self.cost_events.append(dict(body, companyId=parts[2]))
                return 201, self.cost_events[-1]
            if parts[:2] == ["api", "companies"] and len(parts) == 4 and parts[3] == "issues":
                if method == "POST":
                    iid = self.create_issue(body["title"], body.get("description", ""),
                                            body.get("assigneeAgentId"), body.get("parentId"))
                    return 201, self.issues[iid]
                if method == "GET":
                    params = dict(p.split("=", 1) for p in query.split("&") if "=" in p)
                    parents = set(params.get("parentIds", "").split(","))
                    return 200, [i for i in self.issues.values() if i["parentId"] in parents]
            if len(parts) < 3 or parts[:2] != ["api", "issues"] or parts[2] not in self.issues:
                return 404, {"error": "not found"}
            iid = parts[2]
            issue = self.issues[iid]
            action = parts[3] if len(parts) > 3 else None

            if action == "documents" and len(parts) == 5:
                key = parts[4]
                doc = self.documents.get((iid, key))
                if method == "GET":
                    return (200, doc) if doc else (404, {"error": "no such document"})
                if method == "PUT":
                    current_rev = doc["latestRevisionId"] if doc else None
                    if body.get("baseRevisionId") != current_rev:
                        return 409, {"error": "stale baseRevisionId"}
                    rev = f"rev-{next(self._ids)}"
                    n = (doc["revisionNumber"] + 1) if doc else 1
                    self.documents[(iid, key)] = {
                        "key": key, "title": body.get("title", key), "format": body.get("format", "markdown"),
                        "body": body["body"], "latestRevisionId": rev, "revisionNumber": n,
                    }
                    return 200, self.documents[(iid, key)]
            if method == "GET" and action is None:
                return 200, issue
            if method == "GET" and action == "comments":
                return 200, self.comments[iid]
            if method == "POST" and action == "comments":
                c = {"id": f"c{next(self._ids)}", "body": body["body"]}
                self.comments[iid].append(c)
                return 201, c
            if method == "POST" and action == "checkout":
                agent = body["agentId"]
                owner = issue["checkedOutBy"]
                if owner and owner != agent:
                    return 409, {"error": "owned by another agent"}
                if issue["status"] not in body.get("expectedStatuses", []):
                    return 409, {"error": f"status {issue['status']} not expected"}
                issue["checkedOutBy"] = agent
                issue["status"] = "in_progress"
                return 200, issue
            if method == "PATCH" and action is None:
                comment = body.pop("comment", None)
                if "assigneeAgentId" in body:
                    body["assigneeAgentId"] = self.by_short.get(body["assigneeAgentId"], body["assigneeAgentId"])
                issue.update(body)
                issue["checkedOutBy"] = None  # hand-off releases the claim
                self._wake_parent_if_children_done(issue)
                if comment:
                    self.comments[iid].append({"id": f"c{next(self._ids)}", "body": comment})
                return 200, issue
            return 405, {"error": "method not allowed"}

    def _wake_parent_if_children_done(self, issue: dict) -> None:
        """Mimic Paperclip's ``issue_children_completed`` wake for a blocked parent."""
        parent = self.issues.get(issue.get("parentId") or "")
        if not parent or parent["status"] != "blocked":
            return
        kids = [i for i in self.issues.values() if i["parentId"] == parent["id"]]
        if kids and all(k["status"] == "done" for k in kids):
            parent["status"] = "todo"
            parent["wakeReason"] = "issue_children_completed"

    # -- server -----------------------------------------------------------
    def serve(self) -> str:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def _do(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length)) if length else {}
                code, payload = fake.handle(self.command, self.path, body, dict(self.headers))
                data = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = do_PATCH = do_PUT = _do

            def log_message(self, *args):  # keep test output quiet
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def close(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()

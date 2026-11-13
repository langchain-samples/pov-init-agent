"""LangSmith Tool Gateway client: LangSmith-managed tools for the support agent.

Tool Gateway is one place in LangSmith to register the MCP servers agents use, connect
credentials once, and group tools into **kits**. Each kit is one MCP URL. On every call,
LangSmith checks who is calling, applies the organization's tool policies (for example
"approval required for OneDrive"), attaches that caller's own credential, and forwards the call.
The agent never holds a token.

This module is a small, dependency-free MCP client for a kit's endpoint, speaking the stateless
``2026-07-28`` protocol so it can take part in the gateway's approval flow:

  - ``ToolGatewayClient``   — ``tools/list`` and ``tools/call`` against a kit, as one of:
                              a person (personal access token), an end user named by a trusted
                              backend (service key + ``X-LangSmith-Identity``), or a profile.
                              Forwards the current LangSmith trace headers, so every tool call
                              nests inside the agent's own trace.
  - approval (MRTR)         — when a policy requires approval, the gateway answers ``tools/call``
                              with ``resultType: input_required`` and a form elicitation naming
                              the tool, its arguments, and the policy. The client asks a person
                              (``approve`` callback) and retries with ``inputResponses``. A
                              client that can't ask gets ``403 tool_call_requires_approval``:
                              the policy fails closed.
  - missing credentials     — a caller who hasn't connected the upstream account gets ``428``
                              with a sign-in link (``verification_url``); nothing runs.
  - ``kit_tools``           — the kit's tools as LangChain tools. An approval request becomes a
                              LangGraph ``interrupt`` so a human approves or declines in the
                              agent's own UI, then the graph resumes.
  - management helpers      — read and create kits and turn built-in servers on or off (the
                              workspace-wide tool kill switch). These need a personal access
                              token: catalog changes are made by people, not service keys.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx

API_URL = os.environ.get("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com").rstrip("/")
MANAGED_TOOLS = f"{API_URL}/v1/managed-tools"
PROTOCOL_VERSION = "2026-07-28"
APPROVAL_KEY = "langsmith_tool_approval"


def kit_url(kit_id: str) -> str:
    return f"{MANAGED_TOOLS}/kits/{kit_id}/mcp"


def _current_trace_headers() -> dict:
    """``langsmith-trace`` + ``baggage`` from the active run, so gateway tool calls nest under it."""
    try:
        from langsmith.run_helpers import get_current_run_tree

        run = get_current_run_tree()
        return run.to_headers() if run is not None else {}
    except Exception:
        return {}


def policy_from_message(message: str) -> str | None:
    """The policy name in an approval request ("Required by: <policy>")."""
    for line in (message or "").splitlines():
        if line.lower().startswith("required by:"):
            return line.split(":", 1)[1].strip()
    return None


@dataclass
class ToolCallOutcome:
    """What happened to one gateway tool call.

    ``status``: ``ok`` | ``declined`` (approval refused, nothing ran) | ``needs_connection``
    (caller must sign in to the upstream account) | ``blocked`` (policy or permission) | ``error``.
    """

    status: str
    text: str = ""
    is_error: bool = False
    approval: dict | None = None
    verification_url: str | None = None
    http_status: int = 200
    detail: dict = field(default_factory=dict)

    def for_model(self) -> str:
        if self.status == "ok":
            return self.text
        if self.status == "declined":
            return json.dumps({"error": "APPROVAL_DECLINED", "detail": self.text or "A person declined this tool call; it did not run.",
                               "instruction": "Do not retry. Tell the user the action was not approved."})
        if self.status == "needs_connection":
            return json.dumps({"error": "CONNECTION_REQUIRED", "sign_in_url": self.verification_url,
                               "instruction": "The user hasn't connected this account. Give them the sign-in link and stop."})
        return json.dumps({"error": self.status.upper(), "http_status": self.http_status, "detail": self.text[:500]})


class ToolGatewayClient:
    """A kit's MCP endpoint, called as one principal.

    - ``api_key`` alone: a personal access token acts as that person, with their connections.
    - ``api_key`` (service key) + ``identity``: a trusted backend acting for an end user it has
      already authenticated, e.g. ``"demo-idp:00u…"``. Each identity has its own connections.
    - ``api_key`` (service key) + ``profile``: shared, admin-connected credentials.
    """

    def __init__(self, url: str, api_key: str, workspace_id: str, *, identity: str | None = None,
                 profile: str | None = None, client_name: str = "pov-support-agent", timeout: float = 90.0):
        if identity and profile:
            raise ValueError("A call runs as one identity: pass identity or profile, not both.")
        self.url, self.timeout = url, timeout
        self.headers = {"X-Api-Key": api_key, "X-Tenant-Id": workspace_id, "Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream", "MCP-Protocol-Version": PROTOCOL_VERSION}
        if identity:
            self.headers["X-LangSmith-Identity"] = identity
        if profile:
            self.headers["X-LangSmith-Profile"] = profile
        self.meta = {"io.modelcontextprotocol/protocolVersion": PROTOCOL_VERSION,
                     "io.modelcontextprotocol/clientInfo": {"name": client_name, "version": "0.1"},
                     "io.modelcontextprotocol/clientCapabilities": {"elicitation": {"form": {}, "url": {}}}}
        self._id = 0

    def _post(self, method: str, params: dict) -> httpx.Response:
        self._id += 1
        body = {"jsonrpc": "2.0", "id": self._id, "method": method, "params": {**params, "_meta": self.meta}}
        headers = {**self.headers, "Mcp-Method": method, **_current_trace_headers()}
        if method == "tools/call":
            headers["Mcp-Name"] = params["name"]
        return httpx.post(self.url, headers=headers, json=body, timeout=self.timeout)

    @staticmethod
    def _json(resp: httpx.Response):
        text = resp.text
        if "text/event-stream" in resp.headers.get("content-type", ""):
            data = [line[5:].strip() for line in text.splitlines() if line.startswith("data:")]
            text = data[-1] if data else "{}"
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"raw": text}

    def list_tools(self) -> tuple[list[dict], list[dict]]:
        """(tools, missing_credentials) as this principal sees the kit."""
        resp = self._post("tools/list", {})
        body = self._json(resp)
        if resp.status_code == 428:
            return [], body.get("missing") or body.get("credentials") or [body]
        resp.raise_for_status()
        result = body.get("result", {})
        return result.get("tools", []), (result.get("_meta") or {}).get("com.langchain.langsmith/missingCredentials", [])

    def call_tool(self, name: str, arguments: dict, approve: Callable[[dict], str] | None = None,
                  max_rounds: int = 3) -> ToolCallOutcome:
        """Call one tool. ``approve(request) -> "accept" | "decline"`` answers approval forms;
        without it every approval request is declined (fail closed)."""
        params: dict = {"name": name, "arguments": arguments}
        approval = None
        for _ in range(max_rounds):
            resp = self._post("tools/call", params)
            body = self._json(resp)
            if resp.status_code == 428:
                return ToolCallOutcome("needs_connection", http_status=428, detail=body,
                                       verification_url=body.get("verification_url"), text=body.get("detail", ""))
            if resp.status_code >= 400:
                status = "blocked" if resp.status_code in (401, 403, 409, 429) else "error"
                return ToolCallOutcome(status, text=body.get("detail") or json.dumps(body)[:500], is_error=True,
                                       http_status=resp.status_code, detail=body)
            if "error" in body:
                return ToolCallOutcome("error", text=json.dumps(body["error"])[:500], is_error=True, detail=body)
            result = body.get("result", {})
            if result.get("resultType") != "input_required":
                text = "\n".join(c.get("text", "") for c in result.get("content", []) if c.get("type") == "text")
                if approval and result.get("isError") and "declined" in text.lower():
                    return ToolCallOutcome("declined", text=text, is_error=True, approval=approval)
                return ToolCallOutcome("error" if result.get("isError") else "ok", text=text,
                                       is_error=bool(result.get("isError")), approval=approval, detail=result)
            responses = {}
            for key, req in (result.get("inputRequests") or {}).items():
                p = req.get("params", {})
                if p.get("mode") == "url":
                    return ToolCallOutcome("needs_connection", verification_url=p.get("url"), text=p.get("message", ""),
                                           detail=req)
                approval = {"key": key, "tool": name, "arguments": arguments, "message": p.get("message", ""),
                            "policy": policy_from_message(p.get("message", ""))}
                decision = approve(approval) if approve else "decline"
                responses[key] = {"action": "accept", "content": {}} if decision == "accept" else {"action": "decline"}
                approval["decision"] = decision
            params = {"name": name, "arguments": arguments, "inputResponses": responses}
            if "requestState" in result:
                params["requestState"] = result["requestState"]
        return ToolCallOutcome("error", text="too many input_required rounds", is_error=True, approval=approval)


def kit_tools(gateway: ToolGatewayClient, approval: str | Callable[[dict], str] = "interrupt",
              only: set[str] | None = None) -> list:
    """The kit's tools as LangChain ``StructuredTool``s.

    ``approval="interrupt"`` turns each approval request into a LangGraph ``interrupt`` (needs a
    checkpointer); resume with ``Command(resume="accept")`` or ``"decline"``. The tool re-runs on
    resume, which is safe: the first attempt never executed. Pass a callable instead to decide in
    code, or ``"decline"`` to refuse everything.
    """
    from langchain_core.tools import StructuredTool

    def decide(request: dict) -> str:
        if callable(approval):
            return approval(request)
        if approval == "interrupt":
            from langgraph.types import interrupt

            answer = interrupt({"type": "tool_approval", "tool": request["tool"], "policy": request["policy"],
                                "arguments": request["arguments"], "message": request["message"]})
            return "accept" if str(answer).lower() in ("accept", "approve", "approved", "yes", "y") else "decline"
        return "decline"

    def make(spec: dict):
        def run(**kwargs) -> str:
            return gateway.call_tool(spec["name"], kwargs, approve=decide).for_model()

        return StructuredTool.from_function(func=run, name=spec["name"], description=spec.get("description") or spec["name"],
                                            args_schema=spec.get("inputSchema") or {"type": "object", "properties": {}})

    tools, _ = gateway.list_tools()
    return [make(t) for t in tools if only is None or t["name"] in only]


# ── Management API (personal access token) ───────────────────────────────────
def _mgmt(method: str, path: str, pat: str, workspace_id: str, **kwargs):
    resp = httpx.request(method, f"{MANAGED_TOOLS}/{path.lstrip('/')}",
                         headers={"X-Api-Key": pat, "X-Tenant-Id": workspace_id}, timeout=30, **kwargs)
    resp.raise_for_status()
    return resp.json() if resp.content else None


def get_kit(pat: str, workspace_id: str, kit_id: str) -> dict:
    return _mgmt("GET", f"kits/{kit_id}", pat, workspace_id)


def list_servers(pat: str, workspace_id: str) -> list[dict]:
    return (_mgmt("GET", "servers", pat, workspace_id) or {}).get("items", [])


def create_kit(pat: str, workspace_id: str, name: str, tools: list[dict], description: str = "",
               connection_policy: str = "ALLOW_PARTIAL") -> dict:
    """``tools``: ``[{"builtin_server_key": "outlook", "tool_name": "outlook_list_folders"}, …]``."""
    return _mgmt("POST", "kits", pat, workspace_id, json={"name": name, "description": description, "scope": "workspace",
                                                          "connection_policy": connection_policy, "tools": tools})


def kit_tool_links(kit: dict) -> list[dict]:
    """A kit's current tool selection in the shape create/update accept (to save and restore it)."""
    keys = ("builtin_server_key", "server_id", "tool_name", "exposed_name")
    return [{k: t[k] for k in keys if t.get(k)} for t in kit.get("tools", [])]


def update_kit_tools(pat: str, workspace_id: str, kit_id: str, tools: list[dict]) -> dict:
    """Replace a kit's tool selection. ``[]`` removes every tool: the kit's kill switch. Kits have
    no on/off flag, so save ``kit_tool_links(kit)`` first and pass it back to restore."""
    return _mgmt("PATCH", f"kits/{kit_id}", pat, workspace_id, json={"tools": tools})


def list_kits(pat: str, workspace_id: str) -> list[dict]:
    return (_mgmt("GET", "kits", pat, workspace_id) or {}).get("items", [])


def ensure_kit(pat: str, workspace_id: str, name: str, tools: list[dict], **kwargs) -> tuple[dict, bool]:
    """Get the kit with this name, or create it. Kit names are unique (a second create is 409), so
    this keeps notebook cells safe to re-run. Returns (kit, created)."""
    existing = next((k for k in list_kits(pat, workspace_id) if k.get("name") == name), None)
    if existing:
        return get_kit(pat, workspace_id, existing["id"]), False
    return create_kit(pat, workspace_id, name, tools, **kwargs), True


def delete_kit(pat: str, workspace_id: str, kit_id: str) -> None:
    _mgmt("DELETE", f"kits/{kit_id}", pat, workspace_id)


def set_server_enabled(pat: str, workspace_id: str, server_key: str, enabled: bool) -> dict:
    """Turn a built-in (or personal) server on or off for the whole workspace. Calls to a server
    that is off are rejected. Workspace servers can't be turned off yet."""
    return _mgmt("PATCH", f"servers/{server_key}", pat, workspace_id, json={"enabled": enabled})


def _demo() -> None:
    """Self-check for the pure helpers (no network)."""
    assert policy_from_message("Approve this tool call?\n\nTool: x\nRequired by: tool-policy-1\nArguments:") == "tool-policy-1"
    out = ToolCallOutcome("needs_connection", verification_url="https://example.com/connect")
    assert json.loads(out.for_model())["sign_in_url"] == "https://example.com/connect"
    assert json.loads(ToolCallOutcome("declined").for_model())["error"] == "APPROVAL_DECLINED"
    try:
        ToolGatewayClient("u", "k", "w", identity="a", profile="b")
        raise AssertionError("identity and profile together must be rejected")
    except ValueError:
        pass
    print("tool_gateway self-check passed")


if __name__ == "__main__":
    _demo()

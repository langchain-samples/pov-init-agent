"""Read what the model provider actually received, off LLM Gateway traces.

With a data policy's *Trace content* on, the Gateway stores each request **as sent
upstream** — after redaction — in the ``gateway`` tracing project. ``provider_exposure``
finds every Gateway trace for one agent run (by an ``X-Gateway-Test-Id`` header the agent's
model client sends on every call) and reports, per raw PHI value, whether it reached the
provider and in which part of the request:

  - ``user``            the document chunks
  - ``tool``            tool results (e.g. the ``lookup_member`` record)
  - ``assistant args``  tool-call arguments the model emitted earlier in the conversation
  - ``other``           anywhere else in the stored body

Plus the ``[SAFE_TO_USE:<CATEGORY>_xxxxxxxx]`` placeholder categories seen and the
data-policy rules that matched (``rule: <name>`` runs).
"""

from __future__ import annotations

import json
import re
from datetime import datetime

from pov_agent.langsmith.admin_api import find_gateway_runs

PLACEHOLDER_RE = re.compile(r"SAFE_TO_USE:([A-Z_]+?)_[a-z0-9]{8}")


def _parts(inputs: dict) -> list[tuple[str, str]]:
    """(where, text) for each part of one stored Chat Completions request."""
    out: list[tuple[str, str]] = []
    messages = (inputs or {}).get("messages")
    if not isinstance(messages, list):
        return [("other", json.dumps(inputs or {}, default=str))]
    for m in messages:
        if not isinstance(m, dict):
            out.append(("other", json.dumps(m, default=str)))
            continue
        role = m.get("role") or m.get("type") or "other"
        role = {"human": "user", "ai": "assistant"}.get(role, role)
        content = m.get("content")
        out.append((role, content if isinstance(content, str) else json.dumps(content, default=str)))
        if m.get("tool_calls"):
            out.append(("assistant args", json.dumps(m["tool_calls"], default=str)))
    return out


def provider_exposure(client, test_id: str, values: dict[str, str], *, since: datetime,
                      project: str = "gateway", timeout: float = 90.0) -> dict:
    """Where each raw value appears in what the provider received for one agent run.

    ``values`` maps a label to the raw value (e.g. ``{"member_id": "DUMMY-MBR-000123"}``).
    Returns ``{"requests", "content_stored", "rows", "placeholders", "rules"}``.
    """
    hits = find_gateway_runs(client, test_id, since=since, project=project, timeout=timeout)
    trace_ids = sorted({h.trace_id for h in hits}, key=str)
    parts: list[tuple[str, str]] = []
    rules: set[str] = set()
    for trace_id in trace_ids:
        for r in client.list_runs(project_name=project, trace_id=trace_id):
            if r.name.startswith("rule:"):
                rules.add(r.name.split(":", 1)[1].strip())
            if r.run_type == "llm" and r.inputs:
                parts.extend(_parts(r.inputs))
    body = "".join(text for _, text in parts)
    rows = []
    for label, raw in values.items():
        escaped = json.dumps(raw)[1:-1]
        where = sorted({w for w, text in parts if raw in text or escaped in text})
        status = "no content stored" if not body else ("RAW to provider" if where else "redacted / not sent")
        rows.append({"label": label, "value": raw, "status": status, "where": where})
    return {
        "requests": len(trace_ids),
        "content_stored": bool(body),
        "rows": rows,
        "placeholders": sorted(set(PLACEHOLDER_RE.findall(body))),
        "rules": sorted(rules),
    }

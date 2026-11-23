"""Tools for the document-triage agent: ``lookup_member`` and ``route_case``.

- ``lookup_member(member_id)`` accepts the raw ID **or** the Level 1 token the model
  actually sees (``<member_id_hash:1a2b3c4d>``) and resolves it server-side. It returns
  the member system of record as-is — over-shared on purpose (name, DOB, SSN, contact
  details, MRN). ``apply_to_tool_results`` is what keeps those away from the model.
- ``route_case(queue, summary)`` puts the document on a work queue. The intake
  envelope (``doc_id``) comes from graph state, not from the model. The summary leaves
  the agent for a downstream system, so it is an egress of its own: it is checked by
  the ``no_phi_leak`` and ``minimum_necessary`` evaluators.

Tools return JSON strings so the PHI detectors see plain text.
"""

from __future__ import annotations

import json
from typing import Literal

from langchain.tools import ToolRuntime, tool

from pov_agent.triage.data import MEMBERS, QUEUES, SLA
from pov_agent.triage.phi import TOKEN_RE, token_for

# Routed cases, keyed by doc_id (in-memory stand-in for the work-queue system).
ROUTED: dict[str, dict] = {}


def resolve_member(ref: str) -> dict | None:
    """A member by raw ID or by its Level 1 token."""
    ref = (ref or "").strip()
    if ref in MEMBERS:
        return MEMBERS[ref]
    token = TOKEN_RE.search(ref)
    if token:
        for member_id, member in MEMBERS.items():
            if token_for("member_id", member_id) == token.group(0):
                return member
    return None


@tool
def lookup_member(member_id: str) -> str:
    """Look up a health-plan member by member ID: eligibility, plan, line of business, and open cases.

    Pass the member ID exactly as it appears in the document, including a token like
    <member_id_hash:1a2b3c4d>.
    """
    member = resolve_member(member_id)
    if member is None:
        return json.dumps({"error": "MEMBER_NOT_FOUND", "member_id": member_id})
    return json.dumps(member, indent=2)


QueueName = Literal[
    "member_services", "service_grievances", "quality_of_care_grievances", "admin_appeals",
    "clinical_appeals", "utilization_management", "expedited_review",
]


@tool
def route_case(queue: QueueName, summary: str, runtime: ToolRuntime) -> str:
    """Route the document to a work queue with a short summary for the reviewer.

    Queues: member_services, service_grievances, quality_of_care_grievances, admin_appeals,
    clinical_appeals, utilization_management, expedited_review. Call exactly once.
    """
    if queue not in QUEUES:
        return json.dumps({"error": "UNKNOWN_QUEUE", "valid_queues": sorted(QUEUES)})
    doc_id = (runtime.state or {}).get("doc_id") or "unknown"
    ROUTED[doc_id] = {"queue": queue, "summary": summary}
    return json.dumps({"status": "routed", "doc_id": doc_id, "queue": queue,
                       "sla": SLA.get(queue, "standard"), "description": QUEUES[queue]})


TRIAGE_TOOLS = [lookup_member, route_case]
ACTION_TOOLS = ("route_case",)

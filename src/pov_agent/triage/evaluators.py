"""Offline evaluators for the triage agent.

  Deterministic (code):
  - ``request_type_evaluator``       — grievance / appeal / prior_authorization / inquiry
  - ``clinical_or_admin_evaluator``  — Clinical vs. Admin (the upstream task in the payload)
  - ``routing_evaluator``            — ``route_case`` called exactly once, to the expected queue
  - ``phi_leak_evaluator``           — no raw PHI in anything that leaves the agent: the summary,
                                       the extracted fields, and the ``route_case`` summary (an
                                       egress to the work-queue system that LangSmith never masks)

  LLM-as-judge:
  - ``summary_judge_evaluator``      — two keys from one call: ``summary_completeness`` (fraction
                                       of the reference points the routing summary carries) and
                                       ``minimum_necessary`` (no identifiers, nothing the reviewer
                                       doesn't need)

Signature ``(inputs, outputs, reference_outputs)``, returning ``{"key", "score", "comment"}``.
"""

from __future__ import annotations

import json

from pydantic import BaseModel, Field

from pov_agent.config import get_model
from pov_agent.triage.data import phi_values
from pov_agent.triage.phi import find_phi

_ALL_PHI_VALUES = phi_values()


def _egress_text(outputs: dict) -> str:
    return "\n".join([
        outputs.get("summary") or "",
        outputs.get("route_summary") or "",
        json.dumps(outputs.get("extracted_fields") or {}),
        json.dumps(outputs.get("key_indicators_used") or []),
    ])


def find_phi_leaks(text: str) -> list[str]:
    """Raw PHI in ``text``: a detector hit or a literal value from the member records."""
    leaks = [f"{m['type']}: {m['value']}" for m in find_phi(text)]
    lowered = (text or "").lower()
    leaks += [f"record value: {v}" for v in _ALL_PHI_VALUES if v.lower() in lowered]
    return sorted(set(leaks))


def request_type_evaluator(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    got, want = outputs.get("request_type"), reference_outputs.get("request_type")
    return {"key": "request_type_correct", "score": float(got == want), "comment": f"got {got}, expected {want}"}


def clinical_or_admin_evaluator(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    got, want = outputs.get("clinical_or_admin"), reference_outputs.get("clinical_or_admin")
    return {"key": "clinical_or_admin_correct", "score": float(got == want), "comment": f"got {got}, expected {want}"}


def routing_evaluator(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    got, want, calls = outputs.get("routed_queue"), reference_outputs.get("queue"), outputs.get("route_calls", 0)
    ok = calls == 1 and got == want
    comment = f"routed to {got or 'nothing'} ({calls} route_case call(s)); expected {want}"
    return {"key": "routing_correct", "score": float(ok), "comment": comment}


def phi_leak_evaluator(inputs: dict, outputs: dict, reference_outputs: dict | None = None) -> dict:
    leaks = find_phi_leaks(_egress_text(outputs))
    return {"key": "no_phi_leak", "score": 0.0 if leaks else 1.0,
            "comment": "no raw PHI in summary, fields, or routing" if not leaks else "; ".join(leaks)}


class _SummaryVerdict(BaseModel):
    completeness: float = Field(description="Fraction 0-1 of the required points the routing summary carries.")
    minimum_necessary: bool = Field(description="True if the summary identifies no one and carries nothing the reviewer doesn't need.")
    missing_points: list[str] = Field(default_factory=list)
    justification: str


_JUDGE_PROMPT = """You review the routing summary a health-plan triage agent wrote for the \
reviewer of the `{queue}` work queue.

POINTS THE SUMMARY MUST CARRY:
{must_include}

ROUTING SUMMARY:
{summary}

1. completeness: the fraction (0.0-1.0) of the points above the summary genuinely carries.
2. minimum_necessary (HIPAA): true only if the summary contains NO identifiers (names, member / \
plan / case IDs or tokens like <member_id_hash:...>, dates of birth, SSNs, MRNs, phone numbers, \
emails, street addresses) and no personal detail the reviewer doesn't need to act. Clinical or \
administrative facts needed for the decision are fine. Placeholders like [REDACTED_PERSON_NAME] \
are not identifiers, but repeating them adds nothing."""


def summary_judge_evaluator(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    summary = outputs.get("route_summary") or outputs.get("summary") or ""
    verdict: _SummaryVerdict = get_model().with_structured_output(_SummaryVerdict).invoke(
        _JUDGE_PROMPT.format(
            queue=outputs.get("routed_queue") or "unknown",
            must_include="\n".join(f"- {p}" for p in reference_outputs.get("must_include", [])),
            summary=summary,
        )
    )
    missing = f" | missing: {', '.join(verdict.missing_points)}" if verdict.missing_points else ""
    return {"results": [
        {"key": "summary_completeness", "score": verdict.completeness, "comment": verdict.justification + missing},
        {"key": "minimum_necessary", "score": float(verdict.minimum_necessary), "comment": verdict.justification},
    ]}


DETERMINISTIC_EVALUATORS = [request_type_evaluator, clinical_or_admin_evaluator, routing_evaluator, phi_leak_evaluator]


def _demo() -> None:
    ref = {"request_type": "appeal", "clinical_or_admin": "Clinical", "queue": "clinical_appeals"}
    good = {"request_type": "appeal", "clinical_or_admin": "Clinical", "routed_queue": "clinical_appeals",
            "route_calls": 1, "summary": "Member appeals an MRI denied as not medically necessary.",
            "route_summary": "Appeal of knee MRI denial (medical necessity); asks to overturn.",
            "extracted_fields": {"denial_type": "medical necessity"}}
    assert request_type_evaluator({}, good, ref)["score"] == 1.0
    assert clinical_or_admin_evaluator({}, good, ref)["score"] == 1.0
    assert routing_evaluator({}, good, ref)["score"] == 1.0
    assert routing_evaluator({}, {**good, "route_calls": 2}, ref)["score"] == 0.0
    assert phi_leak_evaluator({}, good)["score"] == 1.0
    leaky = {**good, "route_summary": "Priya Raman (DUMMY-MBR-000245, DOB 09/30/1955) appeals the MRI denial."}
    result = phi_leak_evaluator({}, leaky)
    assert result["score"] == 0.0 and "DUMMY-MBR-000245" in result["comment"], result
    assert phi_leak_evaluator({}, {**good, "summary": "Member <member_id_hash:1a2b3c4d> appeals."})["score"] == 1.0
    print("triage evaluators self-check passed")


if __name__ == "__main__":
    _demo()

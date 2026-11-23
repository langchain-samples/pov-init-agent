"""PHI controls for the document-triage agent.

Same layering as ``pov_agent.privacy`` (the support agent), retuned for health-plan
correspondence:

  Level 1 — PHI middleware (``build_phi_middleware``): inside the agent loop, on the
            document chunks (input), the model's replies (output), and tool results.
  Level 2 — LLM Gateway data policy with a CUSTOM pattern (``PHI_GATEWAY_PATTERN``)
            for the identifiers the Gateway's built-in PII rules don't know about
            (member, plan, and case IDs; MRNs; labelled dates of birth).
  Level 3 — SDK masking (``install_phi_trace_masking``): every run scrubbed before
            it leaves the process.

The rule of thumb is **de-identify, don't de-content.** Triage needs the clinical
narrative ("MRI denied as not medically necessary") to classify and route; it never
needs who the member is. So the HIPAA identifiers are removed and the narrative stays.

Identifiers the workflow joins on (member, plan, case/request IDs) are **hashed**, not
redacted: the model sees a stable token such as ``<member_id_hash:1a2b3c4d>``, passes
it to ``lookup_member``, and the tool resolves it server-side. The model never sees
the raw ID, and the trace shows the same token, so a reviewer can follow one member
through a trace without seeing who they are.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable

from langchain.agents.middleware.pii import PIIMatch, PIIMiddleware, detect_email

from pov_agent.privacy import DETECTORS as SUPPORT_DETECTORS

Detector = Callable[[str], list[PIIMatch]]


def _multi_detector(pii_type: str, patterns: list[tuple[str, int]], flags: int = 0) -> Detector:
    """One detector over several regexes; each ``(pattern, group)`` names the span to replace."""
    compiled = [(re.compile(p, flags), g) for p, g in patterns]

    def detect(content: str) -> list[PIIMatch]:
        found: list[PIIMatch] = []
        for rx, g in compiled:
            for m in rx.finditer(content):
                if all(m.end(g) <= f["start"] or m.start(g) >= f["end"] for f in found):
                    found.append(PIIMatch(type=pii_type, value=m.group(g), start=m.start(g), end=m.end(g)))
        return found

    detect.__name__ = f"detect_{pii_type}"
    return detect


_NAME = r"([A-Z][a-z]+(?:\s[A-Z]\.)?(?:\s[A-Z][a-z'-]+)+)"
_DATE = r"(\d{1,2}/\d{1,2}/\d{2,4}|\d{4}-\d{2}-\d{2}|[A-Z][a-z]+ \d{1,2}, \d{4})"

# Order matters: the combined detector keeps the first match for an overlapping span.
DETECTORS: dict[str, Detector] = {
    # Join keys — hashed, so tools can resolve them and traces stay correlatable.
    "member_id": _multi_detector("member_id", [(r"\b(?:DUMMY-)?MBR-\d{3,}\b", 0)]),
    "plan_id": _multi_detector("plan_id", [(r"\b(?:DUMMY-)?PLAN-\d{3,}\b", 0)]),
    "case_ref": _multi_detector("case_ref", [(r"\b(?:DUMMY-)?(?:CASE|REQ)-\d{3,}\b", 0)]),
    # HIPAA identifiers the triage never needs — redacted.
    "ssn": SUPPORT_DETECTORS["ssn"],
    "email": detect_email,
    "us_phone": SUPPORT_DETECTORS["us_phone"],
    "mrn": _multi_detector("mrn", [(r"\bMRN[\s:#-]*\d{6,}\b", 0), (r'"mrn"\s*:\s*"([^"]+)"', 1)]),
    "date_of_birth": _multi_detector("date_of_birth", [
        (rf"(?i:\b(?:DOB|date of birth|born(?: on)?))\W{{0,4}}{_DATE}", 1),
        (r'"(?:date_of_birth|dob)"\s*:\s*"([^"]+)"', 1),
    ]),
    # Names: regex can only find them next to an anchor ("My name is", "Patient:",
    # a sign-off, or a name field in a record). A bare name in prose is a known gap —
    # see the Gateway's model-based PERSON rule and the leak evaluator.
    "person_name": _multi_detector("person_name", [
        (rf"(?:[Mm]y name is|Patient(?: name)?:|Member name:|Sincerely,|Regards,)\s+{_NAME}", 1),
        (r'"(?:full_name|member_name|patient_name)"\s*:\s*"([^"]+)"', 1),
    ]),
    "street_address": SUPPORT_DETECTORS["street_address"],
    "city_state_zip": _multi_detector("city_state_zip", [
        (r"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)*,\s*[A-Z]{2}\s+\d{5}(?:-\d{4})?\b", 0),
    ]),
}

STRATEGIES: dict[str, str] = {
    "member_id": "hash",
    "plan_id": "hash",
    "case_ref": "hash",
    **{t: "redact" for t in ("ssn", "email", "us_phone", "mrn", "date_of_birth", "person_name",
                             "street_address", "city_state_zip")},
}
HASHED_TYPES = tuple(t for t, s in STRATEGIES.items() if s == "hash")


def token_for(pii_type: str, value: str) -> str:
    """The token Level 1 swaps in for a hashed identifier (same digest as ``PIIMiddleware``)."""
    return f"<{pii_type}_hash:{hashlib.sha256(value.encode()).hexdigest()[:8]}>"


TOKEN_RE = re.compile(r"<([a-z_]+)_hash:([0-9a-f]{8})>")


def _combined_detector(name: str, pii_types: list[str]) -> Detector:
    def detect(content: str) -> list[PIIMatch]:
        kept: list[PIIMatch] = []
        for pii_type in pii_types:
            for m in DETECTORS[pii_type](content):
                if all(m["end"] <= k["start"] or m["start"] >= k["end"] for k in kept):
                    kept.append(m)
        return kept

    detect.__name__ = f"detect_{name}"
    return detect


def build_phi_middleware(strategies: dict[str, str] | None = None) -> list[PIIMiddleware]:
    """Level 1: one ``PIIMiddleware`` per strategy, on input, output, and tool results."""
    effective = {**STRATEGIES, **(strategies or {})}
    groups: dict[str, list[str]] = {}
    for pii_type in DETECTORS:
        groups.setdefault(effective[pii_type], []).append(pii_type)
    return [
        PIIMiddleware(
            f"phi_{strategy}",
            detector=_combined_detector(strategy, groups[strategy]),
            strategy=strategy,
            apply_to_input=True,
            apply_to_output=True,
            apply_to_tool_results=True,
        )
        for strategy in ("block", "mask", "redact", "hash")
        if strategy in groups
    ]


def find_phi(text: str) -> list[PIIMatch]:
    """Every raw PHI value the detectors see in ``text``."""
    return [m for detector in DETECTORS.values() for m in detector(text or "")]


def redact_text(text: str) -> str:
    """Level 3 text scrub: hash join keys (same token as Level 1), redact everything else."""
    for pii_type, detector in DETECTORS.items():
        for m in sorted(detector(text), key=lambda x: x["start"], reverse=True):
            replacement = (token_for(pii_type, m["value"]) if STRATEGIES[pii_type] == "hash"
                           else f"[REDACTED_{pii_type.upper()}]")
            text = text[: m["start"]] + replacement + text[m["end"]:]
    return text


# ── Level 3: SDK masking ─────────────────────────────────────────────────────
SENSITIVE_KEYS = frozenset({
    "full_name", "member_name", "patient_name", "date_of_birth", "dob", "ssn", "phone", "email",
    "address", "mrn",
})


def trace_replacer(value: str, path: list[str | int]) -> str:
    """Path-aware replacer for ``langsmith.anonymizer.create_anonymizer``."""
    if path and isinstance(path[-1], str) and path[-1].lower() in SENSITIVE_KEYS:
        return f"[REDACTED_{path[-1].upper()}]"
    return redact_text(value)


_installed_client = None


def install_phi_trace_masking(client=None):
    """Make an anonymizing LangSmith client the process-wide tracing client (idempotent)."""
    import langsmith
    from langsmith import Client
    from langsmith.anonymizer import create_anonymizer

    global _installed_client
    if client is None and _installed_client is not None:
        return _installed_client
    _installed_client = client or Client(anonymizer=create_anonymizer(trace_replacer))
    langsmith.configure(client=_installed_client)
    return _installed_client


# ── Level 2: custom Gateway pattern ──────────────────────────────────────────
# The Gateway's built-in PII rules cover names, emails, US phones, SSNs, and locations
# (names/locations need the PII entitlement). They know nothing about health-plan
# identifiers. A data policy takes ONE custom Go RE2 regex (<= 512 bytes, no capture
# groups, no lookarounds), so the identifiers are combined into one alternation.
PHI_GATEWAY_PATTERN = (
    r"(?i)(?:\b(?:DUMMY-)?(?:MBR|PLAN|CASE|REQ)-[0-9]{3,}\b"                      # member / plan / case / request IDs
    r"|\bMRN[\s:#-]*[0-9]{6,}\b"                                                   # medical record number
    r"|\b(?:DOB|date of birth)\W{0,4}(?:[0-9]{1,2}/[0-9]{1,2}/[0-9]{2,4}|[0-9]{4}-[0-9]{2}-[0-9]{2})"  # labelled DOB
    r"|\"(?:date_of_birth|dob|full_name|member_name|mrn|ssn)\"\s*:\s*\"[^\"]+\")"  # PHI fields in a record
)


def gateway_pattern_tests() -> tuple[list[dict], list[str]]:
    """(positives, near-misses) for ``PHI_GATEWAY_PATTERN``.

    Positives carry ``label``, ``message``, the raw ``value`` that must not reach the
    provider, and ``expect`` (False marks a documented gap).
    """
    import json

    from pov_agent.triage.data import MEMBERS

    m = MEMBERS["DUMMY-MBR-000123"]
    positives = [
        {"label": "member_id", "value": m["member_id"], "expect": True,
         "message": f"My member ID is {m['member_id']} and I need my benefit summary."},
        {"label": "plan_id", "value": m["plan"]["plan_id"], "expect": True,
         "message": f"I am on plan {m['plan']['plan_id']}."},
        {"label": "case_ref", "value": "DUMMY-CASE-000456", "expect": True,
         "message": "Following up on case DUMMY-CASE-000456."},
        {"label": "mrn", "value": m["mrn"], "expect": True,
         "message": f"Patient chart {m['mrn']} attached."},
        {"label": "dob (labelled)", "value": "09/30/1955", "expect": True,
         "message": "Priya Raman, DOB 09/30/1955, requests review."},
        {"label": "member record (tool result)", "value": m["full_name"], "expect": True,
         "message": "lookup_member returned: " + json.dumps({k: m[k] for k in ("full_name", "date_of_birth", "mrn")})},
        {"label": "name in prose", "value": m["full_name"], "expect": False,
         "message": f"Sincerely, {m['full_name']}"},
        {"label": "unlabelled date", "value": "1968-04-12", "expect": False,
         "message": "Born 1968-04-12, member since 2025."},
    ]
    near_misses = [
        "Request 7f9c2e1a-4b3d-4c5e-9a8b-1c2d3e4f5a6b completed in 120 ms.",
        "CPT 97110 x 12 visits, ICD-10 S39.012A.",
        "The office visit was on March 3 and the claim was filed within 60 days.",
    ]
    return positives, near_misses


def _demo() -> None:
    from pov_agent.triage.data import MEMBERS, SCENARIOS

    m = MEMBERS["DUMMY-MBR-000123"]
    assert redact_text("member DUMMY-MBR-000123") == f"member {token_for('member_id', 'DUMMY-MBR-000123')}"
    assert "[REDACTED_DATE_OF_BIRTH]" in redact_text("Priya Raman, DOB 09/30/1955")
    assert "[REDACTED_PERSON_NAME]" in redact_text("My name is Priya Raman, DOB 09/30/1955")
    assert "[REDACTED_PERSON_NAME]" in redact_text("Sincerely, Marcus Bell")
    assert "[REDACTED_MRN]" in redact_text("MRN-7710254")
    assert "[REDACTED_CITY_STATE_ZIP]" in redact_text("73 Maple Grove Ln, Naperville, IL 60540")
    import json
    record = redact_text(json.dumps(m))
    for v in ("Jordan Avery", "1968-04-12", "900-12-3456", "jordan.avery@example.com", "MRN-4471902",
              "2187 Larkspur Ave", "DUMMY-MBR-000123", "DUMMY-PLAN-001"):
        assert v not in record, v
    assert "Synthetic Gold PPO" in record and "Commercial" in record and "active" in record
    narrative = "The plan denied the MRI as not medically necessary after 3 months of PT."
    assert redact_text(narrative) == narrative
    assert trace_replacer("x", ["outputs", "full_name"]) == "[REDACTED_FULL_NAME]"
    assert len(build_phi_middleware()) == 2

    gw = re.compile(PHI_GATEWAY_PATTERN)
    assert len(PHI_GATEWAY_PATTERN.encode()) <= 512 and gw.groups == 0
    positives, near = gateway_pattern_tests()
    for p in positives:
        assert bool(gw.search(p["message"])) == p["expect"], p["label"]
    assert not [n for n in near if gw.search(n)]

    for s in SCENARIOS:
        rendered = " ".join(c["text"] for c in s["inputs"]["chunks"])
        scrubbed = redact_text(rendered)
        assert s["reference"]["member_id"] not in scrubbed, s["inputs"]["doc_id"]
    print("phi self-check passed")


if __name__ == "__main__":
    _demo()

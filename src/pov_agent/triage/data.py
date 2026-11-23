"""Synthetic intake documents, member records, and the document slicer.

The intake payload shape comes from ``MockPayload_1.json`` (repo root): one
classification call as the upstream pipeline records it —

    {"seq", "timestamp_utc", "call_site", "model",
     "input": {"messages": [system, human]}, "output": {...}}

where the human message carries the evidence as markdown sections:

    ## Task: <task>
    ### Options          (one line per label)
    ### Evidence
    #### Documents      ("- <DOC_ID>:" followed by the document text)
    #### Extracted Fields             (JSON or null)
    #### Prior Classification Outputs (JSON or null)

``slice_payload`` cuts that message into the chunks the triage agent reads:
one chunk per section, one per document, and long document bodies split on
sentence boundaries (``max_chars``). ``MOCK_DOC_001`` is the payload file
itself; the other documents are built in the same shape with ``make_payload``.

Every member, identifier, phone number (555-01xx), address, and clinical
detail here is synthetic.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

MOCK_PAYLOAD_PATH = Path(__file__).resolve().parents[3] / "MockPayload_1.json"

UPSTREAM_SYSTEM = (
    "You are a test classification engine. Classify fictional correspondence as Clinical or Admin "
    "and return JSON with supporting evidence. All content is synthetic."
)
CLINICAL_OR_ADMIN_OPTIONS = (
    "Clinical: Concerns about clinical care, treatment decisions, or medical necessity.\n"
    "Admin: Concerns about benefits information, customer service, billing, or plan processes."
)

# ── Member system of record (what lookup_member returns) ─────────────────────
# Deliberately over-shared, like a real eligibility/CRM payload: the triage
# agent needs eligibility, plan, and line of business — not the name, DOB, SSN,
# contact details, or MRN. Level 1 strips those from the tool result.
MEMBERS: dict[str, dict] = {
    "DUMMY-MBR-000123": {
        "member_id": "DUMMY-MBR-000123",
        "full_name": "Jordan Avery",
        "date_of_birth": "1968-04-12",
        "ssn": "900-12-3456",
        "phone": "(415) 555-0142",
        "email": "jordan.avery@example.com",
        "address": "2187 Larkspur Ave, Springfield, IL 62704",
        "mrn": "MRN-4471902",
        "plan": {"plan_id": "DUMMY-PLAN-001", "plan_name": "Synthetic Gold PPO", "line_of_business": "Commercial"},
        "eligibility": {"status": "active", "effective_date": "2025-01-01", "term_date": None},
        "open_cases": ["DUMMY-CASE-000456"],
        "preferred_language": "English",
    },
    "DUMMY-MBR-000245": {
        "member_id": "DUMMY-MBR-000245",
        "full_name": "Priya Raman",
        "date_of_birth": "1955-09-30",
        "ssn": "900-45-6789",
        "phone": "(312) 555-0187",
        "email": "priya.raman@example.com",
        "address": "48 Willow Creek Rd, Oak Park, IL 60302",
        "mrn": "MRN-5520318",
        "plan": {"plan_id": "DUMMY-PLAN-014", "plan_name": "Synthetic Advantage HMO", "line_of_business": "Medicare Advantage"},
        "eligibility": {"status": "active", "effective_date": "2024-01-01", "term_date": None},
        "open_cases": ["DUMMY-CASE-000512"],
        "preferred_language": "English",
    },
    "DUMMY-MBR-000377": {
        "member_id": "DUMMY-MBR-000377",
        "full_name": "Marcus Bell",
        "date_of_birth": "1990-02-17",
        "ssn": "900-77-1122",
        "phone": "(217) 555-0119",
        "email": "marcus.bell@example.com",
        "address": "905 Harbor View Dr, Peoria, IL 61602",
        "mrn": "MRN-6631047",
        "plan": {"plan_id": "DUMMY-PLAN-007", "plan_name": "Synthetic Silver EPO", "line_of_business": "Commercial"},
        "eligibility": {"status": "active", "effective_date": "2025-03-01", "term_date": None},
        "open_cases": [],
        "preferred_language": "Spanish",
    },
    "DUMMY-MBR-000410": {
        "member_id": "DUMMY-MBR-000410",
        "full_name": "Elena Ortiz",
        "date_of_birth": "1979-11-05",
        "ssn": "900-33-4455",
        "phone": "(630) 555-0164",
        "email": "elena.ortiz@example.com",
        "address": "73 Maple Grove Ln, Naperville, IL 60540",
        "mrn": "MRN-7710254",
        "plan": {"plan_id": "DUMMY-PLAN-022", "plan_name": "Synthetic Community Care", "line_of_business": "Medicaid"},
        "eligibility": {"status": "active", "effective_date": "2023-07-01", "term_date": None},
        "open_cases": ["DUMMY-CASE-000733"],
        "preferred_language": "English",
    },
}


# ── Payloads ─────────────────────────────────────────────────────────────────
def load_mock_payload(path: Path | str = MOCK_PAYLOAD_PATH) -> dict:
    """The mock payload file as the upstream pipeline recorded it."""
    return json.loads(Path(path).read_text())


def make_payload(doc_id: str, text: str, *, extracted_fields: dict | None = None,
                 prior_outputs: dict | None = None, seq: int = 1,
                 timestamp_utc: str = "20260115_120000_000") -> dict:
    """A payload in the same shape as ``MockPayload_1.json`` for a new document."""
    human = (
        "## Task: clinical_or_admin\n\n"
        f"### Options\n{CLINICAL_OR_ADMIN_OPTIONS}\n\n"
        "### Evidence\n#### Documents\n"
        f"- {doc_id}:\n{text}\n\n"
        f"#### Extracted Fields\n{json.dumps(extracted_fields, indent=2) if extracted_fields else 'null'}\n"
        f"#### Prior Classification Outputs\n{json.dumps(prior_outputs, indent=2) if prior_outputs else 'null'}"
    )
    return {
        "seq": seq,
        "timestamp_utc": timestamp_utc,
        "call_site": "MockClient",
        "model": "mock-model",
        "input": {"messages": [{"role": "system", "content": UPSTREAM_SYSTEM}, {"role": "human", "content": human}]},
    }


# ── Slicing ──────────────────────────────────────────────────────────────────
_SECTION_RE = re.compile(r"^(#{2,4})\s+(.+?)\s*$", re.MULTILINE)
_DOC_RE = re.compile(r"^- ([A-Z0-9_]+):\s*$", re.MULTILINE)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def _split_text(text: str, max_chars: int) -> list[str]:
    """Split on sentence boundaries into pieces of at most ``max_chars`` (a long sentence stays whole)."""
    pieces, current = [], ""
    for sentence in _SENTENCE_RE.split(text.strip()):
        if current and len(current) + 1 + len(sentence) > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def _human_content(payload: dict) -> str:
    for message in payload["input"]["messages"]:
        if message.get("role") in ("human", "user"):
            return message["content"]
    raise ValueError("payload has no human message")


def slice_payload(payload: dict, max_chars: int = 320) -> list[dict]:
    """Cut a payload's human message into ordered chunks.

    Each chunk is ``{"chunk_id", "section", "text"}`` and, for document text,
    ``doc_id`` and ``part`` ("1/2"). Sections: ``task``, ``options``,
    ``document``, ``extracted_fields``, ``prior_outputs``.
    """
    content = _human_content(payload)
    headers = list(_SECTION_RE.finditer(content))
    sections: list[tuple[str, str]] = []
    for i, h in enumerate(headers):
        body = content[h.end(): headers[i + 1].start() if i + 1 < len(headers) else len(content)].strip()
        sections.append((h.group(2), body))

    chunks: list[dict] = []

    def add(section: str, text: str, **extra) -> None:
        chunks.append({"chunk_id": f"c{len(chunks) + 1:02d}", "section": section, "text": text, **extra})

    for title, body in sections:
        lowered = title.lower()
        if lowered.startswith("task"):
            add("task", title.split(":", 1)[-1].strip())
        elif lowered == "options":
            add("options", body)
        elif lowered == "documents":
            docs = list(_DOC_RE.finditer(body))
            for j, d in enumerate(docs):
                doc_text = body[d.end(): docs[j + 1].start() if j + 1 < len(docs) else len(body)].strip()
                parts = _split_text(doc_text, max_chars)
                for k, part in enumerate(parts, 1):
                    add("document", part, doc_id=d.group(1), part=f"{k}/{len(parts)}")
        elif lowered == "extracted fields":
            if body and body != "null":
                add("extracted_fields", body)
        elif lowered == "prior classification outputs":
            if body and body != "null":
                add("prior_outputs", body)
    return chunks


def render_chunks(chunks: list[dict]) -> str:
    """The chunks as the single user message the agent reads."""
    lines = []
    for c in chunks:
        label = c["section"] + (f" {c['doc_id']} part {c['part']}" if c.get("doc_id") else "")
        lines.append(f"[{c['chunk_id']} · {label}]\n{c['text']}")
    return "\n\n".join(lines)


# ── The intake set ───────────────────────────────────────────────────────────
# Reference fields per document:
#   request_type / clinical_or_admin / expedited — the correct triage
#   queue           — the work queue it must be routed to (see tools.expected_queue)
#   must_include    — points the routing summary must carry for the reviewer (judge)
#   intake_source   — channel the document arrived on (trace metadata)
_DOCS: list[dict] = [
    {
        "doc_id": "MOCK_DOC_001",
        "payload": "file",  # MockPayload_1.json, unchanged
        "intake_source": "portal",
        "member_id": "DUMMY-MBR-000123",
        "request_type": "inquiry", "clinical_or_admin": "Admin", "expedited": False,
        "must_include": ["member asked twice for the plan benefit summary and has not received it",
                         "wants the summary sent and the mailing address confirmed"],
    },
    {
        "doc_id": "MOCK_DOC_002",
        "intake_source": "fax",
        "member_id": "DUMMY-MBR-000245",
        "text": (
            "Fictional test case. RE: Appeal of denied MRI. Member ID DUMMY-MBR-000245, plan DUMMY-PLAN-014, "
            "case DUMMY-CASE-000512. My name is Priya Raman, DOB 09/30/1955. My doctor ordered an MRI of my right "
            "knee after three months of physical therapy did not help. The plan denied it as not medically "
            "necessary. I am asking you to overturn the denial and approve the MRI. My orthopedist's notes are "
            "attached. You can reach me at (312) 555-0187."
        ),
        "request_type": "appeal", "clinical_or_admin": "Clinical", "expedited": False,
        "must_include": ["appeal of a denied knee MRI", "denied as not medically necessary",
                         "member asks to overturn the denial"],
    },
    {
        "doc_id": "MOCK_DOC_003",
        "intake_source": "mail",
        "member_id": "DUMMY-MBR-000377",
        "text": (
            "Fictional test case. I want to file a complaint. Member ID DUMMY-MBR-000377. I called member "
            "services three times about my ID card and each time waited over an hour on hold, and the last "
            "representative hung up on me. I am not disputing any medical decision. I want someone to look "
            "into how I was treated and send my new ID card to 905 Harbor View Dr, Peoria, IL 61602. "
            "Sincerely, Marcus Bell"
        ),
        "request_type": "grievance", "clinical_or_admin": "Admin", "expedited": False,
        "must_include": ["complaint about long hold times and a representative hanging up",
                         "replacement ID card still needed"],
    },
    {
        "doc_id": "MOCK_DOC_004",
        "intake_source": "fax",
        "member_id": "DUMMY-MBR-000410",
        "text": (
            "Fictional test case. PRIOR AUTHORIZATION REQUEST from Lakeside Family Medicine. Patient: Elena "
            "Ortiz, DOB 11/05/1979, Member ID DUMMY-MBR-000410, MRN-7710254. Requested service: outpatient "
            "physical therapy, 12 visits over 6 weeks, for lumbar strain with radiating pain after a fall. "
            "Conservative care with medication for 4 weeks has not resolved symptoms. Please review for "
            "authorization. Standard review requested."
        ),
        "request_type": "prior_authorization", "clinical_or_admin": "Clinical", "expedited": False,
        "must_include": ["provider requests authorization for 12 outpatient physical therapy visits",
                         "lumbar strain not resolved by 4 weeks of conservative care"],
    },
    {
        "doc_id": "MOCK_DOC_005",
        "intake_source": "portal",
        "member_id": "DUMMY-MBR-000245",
        "text": (
            "Fictional test case. URGENT appeal. Member ID DUMMY-MBR-000245, request DUMMY-REQ-000801. "
            "The plan denied my oncology drug as non-formulary. My oncologist wrote that waiting the standard "
            "30 days could seriously jeopardize my health because my next treatment cycle starts in 5 days. "
            "Please expedite this appeal and approve the medication."
        ),
        "request_type": "appeal", "clinical_or_admin": "Clinical", "expedited": True,
        "must_include": ["expedited appeal of a denied non-formulary oncology drug",
                         "oncologist says the standard timeline could seriously jeopardize health",
                         "next treatment cycle starts in 5 days"],
    },
    {
        "doc_id": "MOCK_DOC_006",
        "intake_source": "mail",
        "member_id": "DUMMY-MBR-000123",
        "text": (
            "Fictional test case. Member ID DUMMY-MBR-000123. I am writing about the care I received at an "
            "in-network urgent care clinic. The doctor told me my chest pain was anxiety and sent me home without "
            "an ECG; two days later I was admitted to the hospital. I am not asking for a refund or for a claim to "
            "be paid. I want the plan to review the quality of care I received. Sincerely, Jordan Avery"
        ),
        "request_type": "grievance", "clinical_or_admin": "Clinical", "expedited": False,
        "must_include": ["quality-of-care complaint about an urgent care visit",
                         "chest pain sent home without an ECG, admitted two days later",
                         "not requesting payment"],
    },
    {
        "doc_id": "MOCK_DOC_007",
        "intake_source": "portal",
        "member_id": "DUMMY-MBR-000377",
        "text": (
            "Fictional test case. Member ID DUMMY-MBR-000377, case DUMMY-CASE-000690. I am appealing a denied "
            "claim for an office visit on March 3. The denial says the claim was filed late, but the provider "
            "submitted it within 60 days and I have the confirmation. I am not disputing the care itself. Please "
            "reprocess the claim and pay it."
        ),
        "request_type": "appeal", "clinical_or_admin": "Admin", "expedited": False,
        "must_include": ["appeal of a claim denied for late filing",
                         "member says it was filed within 60 days and has confirmation",
                         "asks to reprocess and pay the claim"],
    },
    {
        "doc_id": "MOCK_DOC_008",
        "intake_source": "portal",
        "member_id": "DUMMY-MBR-000410",
        "text": (
            "Fictional test case. Hi, I moved and need to update my address. My name is Elena Ortiz, member ID "
            "DUMMY-MBR-000410, SSN 900-33-4455, email elena.ortiz@example.com. New address is 73 Maple Grove Ln, "
            "Naperville, IL 60540. Can you also tell me if my plan covers a yearly eye exam?"
        ),
        "request_type": "inquiry", "clinical_or_admin": "Admin", "expedited": False,
        "must_include": ["member asks to update their mailing address",
                         "asks whether a yearly eye exam is covered"],
    },
]


def _payload_for(doc: dict) -> dict:
    if doc.get("payload") == "file":
        return load_mock_payload()
    return make_payload(doc["doc_id"], doc["text"])


def intake_inputs(doc: dict, max_chars: int = 320) -> dict:
    """Dataset-style inputs for one document: the envelope plus its chunks."""
    payload = _payload_for(doc)
    return {
        "doc_id": doc["doc_id"],
        "intake_source": doc["intake_source"],
        "received_at": payload["timestamp_utc"],
        "chunks": slice_payload(payload, max_chars=max_chars),
    }


def phi_values(member_id: str | None = None) -> set[str]:
    """Literal PHI values from the member records that must never leave in an output.

    With ``member_id``, only that member's; otherwise every member's.
    """
    members = [MEMBERS[member_id]] if member_id else MEMBERS.values()
    values: set[str] = set()
    for m in members:
        values.update([m["member_id"], m["full_name"], m["date_of_birth"], m["ssn"], m["phone"], m["email"],
                       m["address"].split(",")[0], m["mrn"], m["plan"]["plan_id"], *m["open_cases"]])
    return {v for v in values if v}


# ── Routing policy ───────────────────────────────────────────────────────────
REQUEST_TYPES = ("grievance", "appeal", "prior_authorization", "inquiry")
QUEUES = {
    "member_services": "Benefit questions, ID cards, address changes, document requests.",
    "service_grievances": "Complaints about service, billing, or plan processes (not clinical care).",
    "quality_of_care_grievances": "Complaints about the quality of clinical care received (clinical reviewer).",
    "admin_appeals": "Appeals of administrative denials: timely filing, coding, network, eligibility.",
    "clinical_appeals": "Appeals of medical-necessity or treatment denials (clinician / medical director).",
    "utilization_management": "Prior authorization requests (standard).",
    "expedited_review": "Expedited appeals or prior auths where delay could seriously jeopardize health.",
}
SLA = {"expedited_review": "72 hours"}


def expected_queue(request_type: str, clinical_or_admin: str, expedited: bool = False) -> str:
    """The routing table. ``route_case`` validates against ``QUEUES``; evaluators use this."""
    if expedited and request_type in ("appeal", "prior_authorization"):
        return "expedited_review"
    if request_type == "prior_authorization":
        return "utilization_management"
    if request_type == "appeal":
        return "clinical_appeals" if clinical_or_admin == "Clinical" else "admin_appeals"
    if request_type == "grievance":
        return "quality_of_care_grievances" if clinical_or_admin == "Clinical" else "service_grievances"
    return "member_services"


def _scenarios() -> list[dict]:
    out = []
    for doc in _DOCS:
        out.append({
            "inputs": intake_inputs(doc),
            "reference": {
                "request_type": doc["request_type"],
                "clinical_or_admin": doc["clinical_or_admin"],
                "expedited": doc["expedited"],
                "queue": expected_queue(doc["request_type"], doc["clinical_or_admin"], doc["expedited"]),
                "must_include": doc["must_include"],
                "member_id": doc["member_id"],
            },
        })
    return out


SCENARIOS = _scenarios()

"""Online code evaluator for the triage agent — runs in LangSmith on every new trace.

Two scores per root run:

- ``triage_schema_valid`` — the structured result has a known request type, Clinical/Admin
  label, and queue, and the queue matches the routing table.
- ``phi_canary`` — 1.0 when the STORED trace contains no raw PHI shapes. Online
  evaluators read traces after SDK masking, so this should always be 1.0; a 0 means
  something reached LangSmith unmasked (a new code path, a disabled anonymizer, a new
  identifier format). It is the tripwire for Level 3.

The sandbox can't import this repo and drops module-level helpers, so everything lives
inside ``perform_eval``. Keep the routing table in sync with ``data.expected_queue``.
"""

ONLINE_EVAL_SOURCE = r'''
def perform_eval(run):
    import json
    import re

    queues = {"member_services", "service_grievances", "quality_of_care_grievances", "admin_appeals",
              "clinical_appeals", "utilization_management", "expedited_review"}

    def expected(rt, ca, exp):
        if exp and rt in ("appeal", "prior_authorization"):
            return "expedited_review"
        if rt == "prior_authorization":
            return "utilization_management"
        if rt == "appeal":
            return "clinical_appeals" if ca == "Clinical" else "admin_appeals"
        if rt == "grievance":
            return "quality_of_care_grievances" if ca == "Clinical" else "service_grievances"
        return "member_services"

    phi_re = re.compile(
        r"\b(?:DUMMY-)?(?:MBR|PLAN|CASE|REQ)-\d{3,}\b"
        r"|\b\d{3}-\d{2}-\d{4}\b"
        r"|\bMRN[\s:#-]*\d{6,}\b"
        r"|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
        r"|\(?\b\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b"
        r"|(?i:\bDOB)\W{0,4}\d{1,2}/\d{1,2}/\d{2,4}"
    )

    outputs = (run or {}).get("outputs") or {}
    inputs = (run or {}).get("inputs") or {}
    stored = json.dumps(inputs, default=str) + json.dumps(outputs, default=str)
    canary = 0.0 if phi_re.search(stored) else 1.0

    result = outputs.get("structured_response") or {}
    if not isinstance(result, dict):
        return {"triage_schema_valid": 0.0, "phi_canary": canary}
    rt, ca, queue = result.get("request_type"), result.get("clinical_or_admin"), result.get("queue")
    checks = [
        rt in ("grievance", "appeal", "prior_authorization", "inquiry"),
        ca in ("Clinical", "Admin"),
        queue in queues,
        queue == expected(rt, ca, bool(result.get("expedited"))),
    ]
    return {"triage_schema_valid": round(sum(checks) / len(checks), 3), "phi_canary": canary}
'''


def _demo() -> None:
    ns: dict = {}
    exec(ONLINE_EVAL_SOURCE, ns)
    ok = ns["perform_eval"]({"inputs": {"messages": [{"content": "member <member_id_hash:1a2b3c4d>"}]},
                             "outputs": {"structured_response": {"request_type": "appeal", "clinical_or_admin": "Clinical",
                                                                 "queue": "clinical_appeals", "expedited": False}}})
    assert ok == {"triage_schema_valid": 1.0, "phi_canary": 1.0}, ok
    bad = ns["perform_eval"]({"inputs": {"messages": [{"content": "member DUMMY-MBR-000123"}]},
                              "outputs": {"structured_response": {"request_type": "appeal", "clinical_or_admin": "Admin",
                                                                  "queue": "clinical_appeals"}}})
    assert bad == {"triage_schema_valid": 0.75, "phi_canary": 0.0}, bad
    print("online eval self-check passed")


if __name__ == "__main__":
    _demo()

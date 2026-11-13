"""Online code evaluator — flags retrievals that returned documents the caller can't read.

Attach it to a run rule filtered to the internal KB retriever:
    and(eq(run_type, "retriever"), eq(name, "internal_kb_retriever"))

Each retriever run records the caller's ``allowed_labels`` in its inputs and each document's
``acl`` in its output metadata (``enterprise.retrieve_internal``), so the check needs nothing
else. ``retrieval_acl_ok`` is 1.0 when every document is readable by the caller, 0.0 when any is
not — a permission bypass in the retrieval layer becomes a filterable, alertable score.

Sandbox constraints (same as ``online_eval.py``): one positional ``run`` arg, standard library
only, no network, and everything defined inside the function.
"""


def perform_eval(run):
    inputs = (run or {}).get("inputs") or {}
    outputs = (run or {}).get("outputs") or {}
    allowed = set(inputs.get("allowed_labels") or [])
    docs = outputs.get("output") if isinstance(outputs, dict) else outputs
    if isinstance(outputs, dict) and docs is None:
        docs = outputs.get("documents") or []
    violations = []
    for doc in docs or []:
        meta = (doc or {}).get("metadata") or {}
        if not (set(meta.get("acl") or []) & allowed):
            violations.append(meta.get("id", "?"))
    return {"retrieval_acl_ok": 0.0 if violations else 1.0}

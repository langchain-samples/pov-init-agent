"""Thin REST helpers for the LangSmith admin surfaces the DLP governance module uses.

None of these have a Python SDK wrapper yet, so each goes through the Client's
authenticated ``request_with_retries`` (it adds the API key and workspace
headers), the same way ``automations.py`` creates run rules.

  - LLM Gateway policies  ``/api/v1/platform/gateway-policies``  spend caps, rate limits, data policies
                                                                 (``guard``), header-scoped (role) limits
  - API keys              ``/api/v1/api-key``                    a dedicated agent key + revoke (kill switch)
  - Audit logs            ``/api/v1/audit-logs``                 OCSF events (Enterprise, org admin)
  - Retention             ``/api/v1/ttl-settings``               trace tiers per workspace
  - Alerts                ``/api/v1/platform/alerts/{project}``  cost / error / latency thresholds

``call_gateway`` sends one raw Chat Completions request to the gateway and
reports the status, so a policy block (402 spend, 403 model access or revoked
key, 429 rate limit) is visible as data rather than an exception.

Secrets discipline: ``create_api_key`` returns the new key's secret separately
from its record. Pass the secret straight to the code that needs it; never print
or log it.
"""

from __future__ import annotations

import itertools
import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime

import httpx

from pov_agent.config import LANGSMITH_GATEWAY_URL

GATEWAY_POLICIES = "/api/v1/platform/gateway-policies"


def _request(client, method: str, path: str, *, params=None, body=None):
    kwargs = {}
    if params is not None:
        kwargs["params"] = params
    if body is not None:
        kwargs["json"] = body
    resp = client.request_with_retries(method, path, request_kwargs=kwargs)
    resp.raise_for_status()
    return resp.json() if resp.content else None


def workspace_id(client, project_name: str | None = None) -> str:
    """The current workspace (tenant) id."""
    getter = getattr(client, "_get_tenant_id", None)
    if getter is not None:
        try:
            return str(getter())
        except Exception:
            pass
    if project_name:
        return str(client.read_project(project_name=project_name).tenant_id)
    raise RuntimeError("Could not resolve the workspace id; pass project_name.")


# ── Gateway policies ─────────────────────────────────────────────────────────
def list_gateway_policies(client, policy_type: str | None = None) -> list[dict]:
    return _request(client, "GET", GATEWAY_POLICIES, params={"policy_type": policy_type} if policy_type else None) or []


def upsert_gateway_policy(client, payload: dict) -> dict:
    """Create a policy, or update the one with the same ``subject_matchers``."""
    return _request(client, "POST", GATEWAY_POLICIES, body=payload)


def delete_gateway_policy(client, policy_id: str) -> None:
    _request(client, "DELETE", f"{GATEWAY_POLICIES}/{policy_id}")


def spend_cap_policy(name: str, api_key_id: str, limit_usd: float, window: str = "hourly") -> dict:
    """A spend cap on one API key. Over the cap, the gateway returns 402."""
    return {
        "name": name,
        "policy_type": "spend_cap",
        "action": "block",
        "subject_matchers": [{"key": "api_key_id", "value": api_key_id}],
        "config": {"window": window, "limit_usd": limit_usd},
    }


def rate_limit_policy(name: str, api_key_id: str, requests_per_minute: int, tokens_per_hour: int | None = None) -> dict:
    """A rate limit on one API key. Over the limit, the gateway returns 429 + Retry-After."""
    limits = [{"metric": "requests", "window": "minute", "value": requests_per_minute}]
    if tokens_per_hour:
        limits.append({"metric": "tokens", "window": "hour", "value": tokens_per_hour})
    return {
        "name": name,
        "policy_type": "rate_limit",
        "action": "block",
        "subject_matchers": [{"key": "api_key_id", "value": api_key_id}],
        "config": {"version": 1, "limits": limits},
    }


def subject(api_key_id: str | None = None, workspace_id: str | None = None, user_id: str | None = None,
            **headers: str) -> list[dict]:
    """Subject matchers: built-in keys plus ``X-Gateway-*`` header conditions.

    Header keyword names are the normalized matcher keys (``role`` for ``X-Gateway-Role``).
    Distinct keys are ANDed, so ``subject(api_key_id=k, role="contractor")`` matches only that
    key's requests that carry ``X-Gateway-Role: contractor``.
    """
    out = [{"key": k, "value": v} for k, v in
           (("api_key_id", api_key_id), ("workspace_id", workspace_id), ("user_id", user_id)) if v]
    return out + [{"key": k, "value": v} for k, v in headers.items()]


def scoped_rate_limit_policy(name: str, subject_matchers: list[dict], *, requests_per_minute: int | None = None,
                             tokens_per_minute: int | None = None, requests_per_hour: int | None = None,
                             tokens_per_hour: int | None = None) -> dict:
    """A rate limit on any subject (key, user, workspace, and/or header condition)."""
    limits = [{"metric": metric, "window": window, "value": value} for metric, window, value in (
        ("requests", "minute", requests_per_minute), ("tokens", "minute", tokens_per_minute),
        ("requests", "hour", requests_per_hour), ("tokens", "hour", tokens_per_hour)) if value]
    return {"name": name, "policy_type": "rate_limit", "action": "block",
            "subject_matchers": subject_matchers, "config": {"version": 1, "limits": limits}}


def guard_policy(name: str, api_key_id: str, *, secrets: bool = True, pii: bool = False,
                 custom_pattern: str | None = None, timeout_seconds: float = 2.0, timeout_action: str = "allow") -> dict:
    """A data policy (``guard``) on one API key: redact secrets / PII / one custom RE2 pattern
    from requests before they reach the provider.

    ``pii=True`` needs the PII-redaction entitlement; without it the API rejects the policy.
    ``custom_pattern`` is a single Go RE2 regexp (<= 512 bytes, no capture groups).
    """
    detect = {"pii": pii, "secrets": secrets}
    if custom_pattern:
        detect["custom"] = [{"pattern": custom_pattern}]
    return {"name": name, "policy_type": "guard", "action": "block",
            "subject_matchers": [{"key": "api_key_id", "value": api_key_id}],
            "config": {"version": 1, "detect": detect, "timeout_seconds": timeout_seconds,
                       "timeout_action": timeout_action}}


# ── API keys ─────────────────────────────────────────────────────────────────
def api_key_kind(short_key: str | None) -> str:
    """'personal access token' (lsv2_pt_) or 'service key' (lsv2_sk_) from a key's short prefix."""
    s = short_key or ""
    return "personal access token" if s.startswith("lsv2_pt") else "service key" if s.startswith("lsv2_sk") else "unknown"


def create_api_key(client, description: str, workspace: str | None = None) -> tuple[dict, str]:
    """Create a workspace-scoped API key. Returns (record without secret, secret)."""
    body = {"description": description, "read_only": False}
    if workspace:
        body.update({"workspaces": [workspace], "default_workspace_id": workspace})
    record = _request(client, "POST", "/api/v1/api-key", body=body)
    secret = record.pop("key")
    return record, secret


def revoke_api_key(client, api_key_id: str) -> None:
    _request(client, "DELETE", f"/api/v1/api-key/{api_key_id}")


# ── Calling the gateway directly ─────────────────────────────────────────────
@dataclass
class GatewayResult:
    status: int
    ok: bool
    content: str = ""
    error: str = ""
    retry_after: str | None = None
    usage: dict = field(default_factory=dict)

    def __str__(self) -> str:
        if self.ok:
            return f"{self.status} OK: {self.content[:120]!r}"
        extra = f" (Retry-After {self.retry_after}s)" if self.retry_after else ""
        return f"{self.status} BLOCKED{extra}: {self.error[:200]}"


def call_gateway(
    api_key: str, model: str, message: str, *, headers: dict | None = None,
    base_url: str = LANGSMITH_GATEWAY_URL, timeout: float = 60.0, max_tokens: int = 64,
) -> GatewayResult:
    """One Chat Completions request through the gateway; never raises on HTTP errors."""
    try:
        resp = httpx.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", **(headers or {})},
            json={"model": model.split(":", 1)[-1], "messages": [{"role": "user", "content": message}],
                  "max_completion_tokens": max_tokens},
            timeout=timeout,
        )
    except httpx.HTTPError as exc:
        return GatewayResult(status=0, ok=False, error=f"{type(exc).__name__}: {exc}")
    if resp.status_code == 200:
        data = resp.json()
        content = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        return GatewayResult(status=200, ok=True, content=content, usage=data.get("usage") or {})
    return GatewayResult(status=resp.status_code, ok=False, error=resp.text, retry_after=resp.headers.get("retry-after"))


def direct_provider_call(model: str, message: str, timeout: float = 30.0) -> GatewayResult:
    """The same request sent straight to the provider, bypassing the gateway.

    Used by the egress test: in a process that holds only a LangSmith key, this
    fails because no provider credential exists to send.
    """
    key = os.environ.get("OPENAI_API_KEY", "")
    if not key or key.startswith("lsv2_"):
        return GatewayResult(status=0, ok=False, error="no provider API key in this process (egress blocked by design)")
    return call_gateway(key, model, message, base_url="https://api.openai.com/v1", timeout=timeout)


# ── Gateway traces: what each policy decided ─────────────────────────────────
def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, f"{key}."))
        else:
            out[key] = v
    return out


def policy_outcome(run) -> dict:
    """Read the gateway's policy-evaluation metadata off a gateway trace.

    The gateway stamps ``gateway.policy.matched_*``, ``passed_*``, and
    ``violated_*`` (and, for data policies, ``matched_rules``) on every span.
    """
    meta = _flatten((getattr(run, "extra", None) or {}).get("metadata") or {})

    def pick(suffix):
        for k, v in meta.items():
            if k.endswith(suffix):
                return v
        return None

    violated = pick("policy.violated_names") or []
    return {
        "outcome": "blocked" if violated or (getattr(run, "error", None) and "blocked by gateway" in str(run.error)) else "allowed",
        "violated": violated,
        "passed": pick("policy.passed_names") or [],
        "matched_rules": pick("policy.matched_rules") or {},
        "api_key_id": pick("gateway.api_key_id"),
        "model": meta.get("ls_model_name"),
    }


def find_gateway_runs(client, value: str, *, since: datetime, project: str = "gateway",
                      timeout: float = 60.0, poll: float = 3.0, limit: int = 200) -> list:
    """Gateway traces whose metadata contains ``value`` (for example the value of an
    ``X-Gateway-Test-Id`` or ``X-Gateway-Session-Id`` header the caller sent).

    Polls until the traces are ingested or ``timeout`` passes. Scans at most ``limit`` runs; the
    SDK paginates (the API caps one page at 100), so ``limit`` is applied client-side.
    """
    deadline = time.time() + timeout
    while True:
        runs = itertools.islice(client.list_runs(project_name=project, start_time=since), limit)
        hits = [
            r for r in runs
            if value in json.dumps(_flatten((getattr(r, "extra", None) or {}).get("metadata") or {}), default=str)
        ]
        if hits or time.time() > deadline:
            return hits
        time.sleep(poll)


def gateway_trace_summary(client, hit, project: str = "gateway") -> dict:
    """Summarize one gateway request's whole trace tree from any run in it.

    Reads the documented ``gateway.*`` metadata: request outcome and error reason, caller identity
    (``api_key_id``, ``user_id`` — stamped by the gateway, not the client), every ``X-Gateway-*``
    header, the policies that denied or throttled it (``policy: <name>`` runs), and the data-policy
    rules that matched (``rule: <name>`` runs with ``gateway.rule.matches``).
    """
    runs = list(client.list_runs(project_name=project, trace_id=hit.trace_id))
    meta: dict = {}
    for r in sorted(runs, key=lambda r: 0 if r.parent_run_id is None else 1):
        for k, v in _flatten((getattr(r, "extra", None) or {}).get("metadata") or {}).items():
            meta.setdefault(k, v)
    reserved = ("gateway.request.", "gateway.attempt.", "gateway.policy.", "gateway.rule.", "gateway.api_key",
                "gateway.user", "gateway.organization", "gateway.workspace", "gateway.credential", "gateway.auth")
    rules = {}
    for r in runs:
        if r.name.startswith("rule:"):
            m = _flatten((r.extra or {}).get("metadata") or {})
            rules[r.name.split(":", 1)[1].strip()] = m.get("gateway.rule.matches", 1)
    return {
        "outcome": meta.get("gateway.request.outcome"),
        "error_reason": meta.get("gateway.request.error_reason"),
        "served_model": meta.get("gateway.request.served_model"),
        "api_key_id": meta.get("gateway.api_key_id"),
        "user_id": meta.get("gateway.user_id"),
        "headers": {k[len("gateway."):]: v for k, v in meta.items()
                    if k.startswith("gateway.") and not k.startswith(reserved)},
        "policies_fired": sorted(r.name.split(":", 1)[1].strip() for r in runs if r.name.startswith("policy:")),
        "matched_policies": meta.get("gateway.policy.matched_names") or [],
        "data_policy_rules": rules,
        "runs": len(runs),
    }


# ── SSO / identity provider ──────────────────────────────────────────────────
def get_sso_settings(client) -> list[dict]:
    """The org's SAML SSO configuration (org admin). Empty until SSO is connected."""
    data = _request(client, "GET", "/api/v1/orgs/current/sso-settings")
    return data if isinstance(data, list) else ([data] if data else [])


# ── Audit logs ───────────────────────────────────────────────────────────────
def list_audit_events(client, start: datetime, end: datetime, operations: list[str] | None = None, limit: int = 50) -> list[dict]:
    params = {"start_time": start.isoformat(), "end_time": end.isoformat(), "limit": limit}
    if operations:
        params["operations"] = operations
    return (_request(client, "GET", "/api/v1/audit-logs", params=params) or {}).get("items", [])


def summarize_audit_event(event: dict) -> dict:
    actor = (event.get("actor") or {}).get("user") or {}
    return {
        "time": datetime.fromtimestamp(event.get("time", 0) / 1000).isoformat(timespec="seconds") if event.get("time") else None,
        "operation": (event.get("api") or {}).get("operation"),
        "status": event.get("status"),
        "actor_user": actor.get("uid"),
        "credential": actor.get("credential_uid"),
        "resources": [r.get("uid") if isinstance(r, dict) else r for r in event.get("resources") or []],
    }


# ── Retention ────────────────────────────────────────────────────────────────
def get_ttl_settings(client) -> list[dict]:
    return _request(client, "GET", "/api/v1/ttl-settings") or []


# ── Alerts ───────────────────────────────────────────────────────────────────
def create_alert(
    client, project_id: str, *, name: str, attribute: str, threshold: float, webhook_url: str,
    aggregation: str = "sum", operator: str = "gte", window_minutes: int = 5, filter: str = "",
    description: str = "", webhook_headers: dict | None = None, rule_type: str = "threshold",
    threshold_multiplier: float | None = None, threshold_window_minutes: int | None = None,
) -> dict:
    """An alert on a tracing project, delivered to a webhook.

    ``attribute`` is one of ``total_cost``, ``error_count``, ``latency``,
    ``run_latency``, ``run_count``, ``feedback_score``. ``rule_type="threshold"``
    fires on an absolute value; ``rule_type="change"`` fires when the metric
    moves by ``threshold_multiplier`` relative to the previous
    ``threshold_window_minutes`` (spike detection). The webhook config mirrors
    the UI's URL / Headers / Request Body Template fields.
    """
    rule = {
        "name": name, "description": description or name, "type": rule_type,
        "attribute": attribute, "aggregation": aggregation, "operator": operator,
        "threshold": threshold, "window_minutes": window_minutes, "filter": filter,
    }
    if threshold_multiplier is not None:
        rule["threshold_multiplier"] = threshold_multiplier
    if threshold_window_minutes is not None:
        rule["threshold_window_minutes"] = threshold_window_minutes
    body = {
        "rule": rule,
        "actions": [{"target": "webhook", "config": {
            "url": webhook_url, "headers": json.dumps(webhook_headers or {}), "body": "{}",
        }}],
    }
    return _request(client, "POST", f"/api/v1/platform/alerts/{project_id}", body=body)


def delete_alert(client, project_id: str, alert_rule_id: str) -> None:
    _request(client, "DELETE", f"/api/v1/platform/alerts/{project_id}/{alert_rule_id}")


def _demo() -> None:
    """Self-check for the pure helpers (no network)."""
    p = spend_cap_policy("cap", "key-1", 0.01)
    assert p["policy_type"] == "spend_cap" and p["config"] == {"window": "hourly", "limit_usd": 0.01}
    r = rate_limit_policy("rl", "key-1", 3, tokens_per_hour=1000)
    assert [x["metric"] for x in r["config"]["limits"]] == ["requests", "tokens"]

    class _Run:
        extra = {"metadata": {"gateway.policy.violated_names": ["demo-rate-limit"],
                              "gateway": {"api_key_id": "key-1"}, "ls_model_name": "gpt-5.4-nano"}}
        error = None

    out = policy_outcome(_Run())
    assert out["outcome"] == "blocked" and out["violated"] == ["demo-rate-limit"] and out["api_key_id"] == "key-1"
    assert str(GatewayResult(status=429, ok=False, error="blocked", retry_after="12")).startswith("429 BLOCKED (Retry-After 12s)")
    assert subject(api_key_id="k", role="contractor") == [{"key": "api_key_id", "value": "k"}, {"key": "role", "value": "contractor"}]
    s = scoped_rate_limit_policy("r", subject(api_key_id="k"), requests_per_minute=2, tokens_per_minute=500)
    assert [(x["metric"], x["window"]) for x in s["config"]["limits"]] == [("requests", "minute"), ("tokens", "minute")]
    g = guard_policy("g", "k", custom_pattern="abc")
    assert g["policy_type"] == "guard" and g["config"]["detect"] == {"pii": False, "secrets": True, "custom": [{"pattern": "abc"}]}
    assert api_key_kind("lsv2_pt_abc") == "personal access token" and api_key_kind("lsv2_sk_x") == "service key"
    print("admin_api self-check passed")


if __name__ == "__main__":
    _demo()

"""REST helpers for LLM Gateway runtime (semantic) policies on a self-hosted LangSmith install.

A runtime policy is a Gateway policy of type ``eval``. It runs an evaluator on every request it
matches and turns the evaluator's answer into an action (allow / warn / block):

  - ``target="model_call"``  — evaluated **before the request reaches the model** (input blocking).
  - ``target="tool_call"``   — evaluated **after the model selects a tool, before the tool runs**
                               (output blocking: the model's reply never reaches the downstream
                               system).
  - ``source="jev"``         — a decision model (TypeSafe Jev) answers yes/no questions; this is
                               the "LLM as a judge" semantic layer.
  - ``source="webhook"``     — your own service decides (deterministic layer).
  - ``on_error``             — what happens when the evaluator is unavailable: ``block`` fails
                               closed, ``allow`` fails open.

Endpoints (none have SDK wrappers yet):

  - ``/api/v1/platform/workspaces/current/gateway-policies``  create / update ``eval`` policies
                                                               (from the evaluator's workspace)
  - ``/api/v1/platform/gateway-policies/{id}``                read / delete any policy
  - ``/api/v1/platform/evaluators``                           decision-model evaluators
  - ``/api/v1/playground-settings``                           model configurations
                                                               (``custom/<name>`` on the Gateway)
  - ``/gateway/v1/chat/completions``, ``/gateway/v1/systemone``  the self-hosted Gateway

Secrets discipline: the API key is read from the environment and only ever placed in request
headers. Nothing here prints or logs it.
"""

from __future__ import annotations

import copy
import json
import os
import re
from dataclasses import dataclass, field

import httpx

JUDGE_CONFIG_NAME = "jev-saas"                      # decision-model configuration (TypeSafe Jev)
GENERAL_MODEL_CONFIG_NAME = "gpt-5.6-luna-ls-gateway"
BLOCK_PREFIX = "⛔ LangSmith Gateway:"
RUNTIME_POLICIES = "/platform/workspaces/current/gateway-policies"
POLICIES = "/platform/gateway-policies"


@dataclass
class SelfHosted:
    """Connection details for one workspace of a self-hosted LangSmith install."""

    url: str
    api_key: str = field(repr=False)
    workspace_id: str

    @classmethod
    def from_env(cls) -> "SelfHosted":
        required = {
            "LANGSMITH_SH_INSTANCE_API_KEY": "an org-admin key for the self-hosted install",
            "LANGSMITH_SH_URL": "the install's base URL, e.g. https://langsmith.example.com",
            "LANGSMITH_SH_WORKSPACE_ID": "the workspace id (the UUID after /o/ in the UI URL)",
        }
        missing = [f"{name} ({hint})" for name, hint in required.items() if not os.environ.get(name)]
        if missing:
            raise RuntimeError("Set in .env: " + "; ".join(missing))
        return cls(
            url=os.environ["LANGSMITH_SH_URL"].rstrip("/"),
            api_key=os.environ["LANGSMITH_SH_INSTANCE_API_KEY"],
            workspace_id=os.environ["LANGSMITH_SH_WORKSPACE_ID"],
        )

    @property
    def api_url(self) -> str:
        return f"{self.url}/api/v1"

    @property
    def gateway_url(self) -> str:
        return f"{self.url}/gateway/v1"

    @property
    def host(self) -> str:
        return self.url.split("//", 1)[-1].split("/", 1)[0]

    def _headers(self) -> dict:
        return {"x-api-key": self.api_key, "X-Tenant-Id": self.workspace_id}

    def gateway_headers(self, **gateway_headers: str) -> dict:
        """Auth for the Gateway plus ``X-Gateway-<Name>`` headers (``app="x"`` -> ``X-Gateway-App: x``)."""
        out = {"Authorization": f"Bearer {self.api_key}", "X-Tenant-Id": self.workspace_id}
        for k, v in gateway_headers.items():
            out["X-Gateway-" + "-".join(p.capitalize() for p in k.split("_"))] = v
        return out

    def request(self, method: str, path: str, *, body=None, params=None, timeout: float = 60.0):
        resp = httpx.request(method, f"{self.api_url}{path}", headers=self._headers(), json=body,
                             params=params, timeout=timeout)
        if resp.status_code >= 400:
            raise RuntimeError(f"{method} {path} -> {resp.status_code}: {resp.text[:400]}")
        return resp.json() if resp.content and resp.content.strip() != b"null" else None

    def client(self, **kwargs):
        """A LangSmith client for this install (``**kwargs`` e.g. ``anonymizer=``)."""
        from langsmith import Client

        return Client(api_url=self.api_url, api_key=self.api_key, workspace_id=self.workspace_id, **kwargs)


# ── Model configurations (``custom/<name>`` on the Gateway) ──────────────────
def list_model_configs(sh: SelfHosted) -> list[dict]:
    return sh.request("GET", "/playground-settings") or []


def get_model_config(sh: SelfHosted, name: str) -> dict | None:
    return next((c for c in list_model_configs(sh) if c.get("name") == name), None)


def create_model_config(sh: SelfHosted, name: str, *, like: str = GENERAL_MODEL_CONFIG_NAME,
                        model: str | None = None, base_url: str | None = None, description: str = "") -> dict:
    """A new OpenAI-compatible model configuration, copied from ``like`` with a new model / base URL.

    In production the approved configuration points at the in-network endpoint (vLLM, Ollama,
    Azure OpenAI private endpoint, ...); the Gateway reaches it because it runs in the same network.
    """
    base = get_model_config(sh, like)
    if base is None:
        raise RuntimeError(f"Model configuration {like!r} not found in this workspace.")
    settings = copy.deepcopy(base["settings"])
    if model:
        settings["kwargs"]["model"] = model
    if base_url:
        settings["kwargs"]["base_url"] = base_url
    return sh.request("POST", "/playground-settings", body={"name": name, "settings": settings, "description": description})


def delete_model_config(sh: SelfHosted, config_id: str) -> None:
    sh.request("DELETE", f"/playground-settings/{config_id}")


# ── Decision-model (Jev) evaluators ──────────────────────────────────────────
def _jev_manifest(questions: dict[str, str], template: str, judge_settings: dict) -> dict:
    variables = sorted(set(re.findall(r"\{\{\s*(\w+)\s*\}\}", template)))
    judge = copy.deepcopy(judge_settings)
    judge.setdefault("kwargs", {})["questions"] = {k: {"type": "noul", "instructions": v} for k, v in questions.items()}
    prompt = {"lc": 1, "type": "constructor", "id": ["langchain", "prompts", "prompt", "PromptTemplate"],
              "kwargs": {"input_variables": variables, "template_format": "mustache", "template": template}}
    return {
        "lc": 1, "type": "constructor", "id": ["langchain", "schema", "runnable", "RunnableSequence"],
        "kwargs": {
            "first": {"lc": 1, "type": "constructor", "id": ["langchain_core", "prompts", "structured", "StructuredPrompt"],
                      "kwargs": {"messages": [{"lc": 1, "type": "constructor",
                                               "id": ["langchain", "prompts", "chat", "HumanMessagePromptTemplate"],
                                               "kwargs": {"prompt": prompt}}],
                                 "input_variables": variables,
                                 "schema": {"title": "extract", "type": "object", "description": "Decision questions.",
                                            "properties": {k: {"type": "boolean", "description": v} for k, v in questions.items()},
                                            "required": list(questions)}}},
            "last": judge,
        },
    }


def create_jev_evaluator(sh: SelfHosted, name: str, questions: dict[str, str], template: str, *,
                         variable_mapping: dict[str, str], judge_config: str = JUDGE_CONFIG_NAME) -> dict:
    """A decision-model evaluator: a prompt repo (template + questions) and the evaluator that runs it.

    ``questions`` maps an answer key to a yes/no question; each key becomes an outcome a policy can
    act on. ``variable_mapping`` maps template variables to what the Gateway passes in
    (``{"inputs": "input"}`` for the conversation, ``{"outputs": "output"}`` for the model's tool call).
    Returns ``{"id", "name", "repo", "questions"}``.
    """
    judge = get_model_config(sh, judge_config)
    if judge is None:
        raise RuntimeError(f"Decision-model configuration {judge_config!r} not found (Settings → Model configurations).")
    repo = re.sub(r"[^a-z0-9-]", "-", f"eval-{name}".lower())
    sh.request("POST", "/repos", body={"repo_handle": repo, "is_public": False,
                                       "description": f"Runtime policy evaluator: {name}"})
    sh.request("POST", f"/commits/-/{repo}", body={"manifest": _jev_manifest(questions, template, judge["settings"]),
                                                   "parent_commit": None})
    ev = sh.request("POST", "/platform/evaluators", body={
        "name": name, "type": "decision_model",
        "llm_evaluator": {"prompt_repo_handle": repo, "commit_hash_or_tag": "latest",
                          "playground_settings_id": judge["id"], "variable_mapping": variable_mapping},
    })["evaluator"]
    return {"id": ev["id"], "name": name, "repo": repo, "questions": questions}


def delete_jev_evaluator(sh: SelfHosted, evaluator: dict) -> None:
    sh.request("DELETE", f"/platform/evaluators/{evaluator['id']}")
    sh.request("DELETE", f"/repos/-/{evaluator['repo']}")


def decide(sh: SelfHosted, text: str, questions: dict[str, str], *, model: str = f"custom/{JUDGE_CONFIG_NAME}",
           timeout: float = 30.0, **gateway_headers: str) -> dict[str, float]:
    """Ask the decision model directly through the Gateway (System One API).

    Returns ``{question_key: probability_true}``. Used by app-side middleware (semantic routing,
    output screening) — the same judge the Gateway policies use.
    """
    resp = httpx.post(f"{sh.gateway_url}/systemone", headers=sh.gateway_headers(**gateway_headers), timeout=timeout,
                      json={"state": text, "model": model,
                            "questions": {k: {"type": "noul", "instructions": v} for k, v in questions.items()}})
    resp.raise_for_status()
    answers = resp.json().get("answers", {})
    return {k: float(answers.get(k, {}).get("noul", 0.0)) for k in questions}


# ── Runtime (eval) policies ──────────────────────────────────────────────────
def matchers(sh: SelfHosted, **headers: str) -> list[dict]:
    """Workspace matcher plus ``X-Gateway-*`` header conditions (``app="x"`` matches ``X-Gateway-App: x``).

    Distinct keys are ANDed, so a header condition confines a policy to the requests that carry it.
    """
    return [{"key": "workspace_id", "value": sh.workspace_id}, *({"key": k, "value": v} for k, v in headers.items())]


def semantic_policy(name: str, evaluator: dict, subject_matchers: list[dict], *, target: str = "model_call",
                    action: str = "block", message: str = "Blocked by a runtime policy.", on_error: str = "block",
                    timeout_seconds: float = 5.0, description: str = "") -> dict:
    """An LLM-as-judge policy: when any of the evaluator's questions answers *yes*, take ``action``
    (``block`` or ``warn``). ``on_error="block"`` blocks with the same message when the judge is down."""
    messages = {action: message}
    if on_error == "block":
        messages.setdefault("block", message)
    return {
        "name": name, "description": description or None, "policy_type": "eval", "action": "block", "enabled": True,
        "subject_matchers": subject_matchers,
        "config": {
            "version": 2, "source": "jev", "layer": "semantic", "target": target,
            "evaluator": {"evaluator_id": evaluator["id"]},
            "decision": {"outcomes": {q: {"true": action} for q in evaluator["questions"]},
                         "messages": messages, "unmatched": "allow"},
            "on_error": on_error, "timeout_seconds": timeout_seconds,
        },
    }


def webhook_policy(name: str, url: str, subject_matchers: list[dict], *, target: str = "model_call",
                   message: str = "Blocked by the DLP service.", on_error: str = "block",
                   timeout_seconds: float = 2.0) -> dict:
    """A deterministic policy that asks your own service; it answers ``{"result": {"action": "deny"}}`` to block."""
    return {
        "name": name, "policy_type": "eval", "action": "block", "enabled": True, "subject_matchers": subject_matchers,
        "config": {
            "version": 2, "source": "webhook", "layer": "deterministic", "target": target,
            "webhook": {"url": url, "request_key": "input", "response_key": "result",
                        "send_fields": ["target", "inputs.messages"]},
            "output": {"fields": {"action": {"type": "enum", "values": ["deny"]}}},
            "decision": {"outcomes": {"action": {"deny": "block"}}, "messages": {"block": message}, "unmatched": "allow"},
            "on_error": on_error, "timeout_seconds": timeout_seconds,
        },
    }


def create_runtime_policy(sh: SelfHosted, payload: dict) -> dict:
    return sh.request("POST", RUNTIME_POLICIES, body=payload)


def update_runtime_policy(sh: SelfHosted, policy_id: str, **fields) -> dict:
    """Change ``config``, ``enabled``, ... of an ``eval`` policy (from the evaluator's workspace)."""
    return sh.request("PATCH", f"{RUNTIME_POLICIES}/{policy_id}", body=fields)


def delete_policy(sh: SelfHosted, policy_id: str) -> None:
    sh.request("DELETE", f"{POLICIES}/{policy_id}")


def list_policies(sh: SelfHosted, policy_type: str | None = None) -> list[dict]:
    return sh.request("GET", POLICIES, params={"policy_type": policy_type} if policy_type else None) or []


# ── Calling the Gateway ──────────────────────────────────────────────────────
@dataclass
class GatewayReply:
    status: int
    outcome: str = ""
    reason: str = ""
    content: str = ""
    tool_calls: list = field(default_factory=list)
    served_by: str = ""
    error: str = ""
    latency_s: float = 0.0

    @property
    def blocked(self) -> bool:
        return self.outcome == "circuit_broken" or self.content.startswith(BLOCK_PREFIX)

    def __str__(self) -> str:
        if self.error:
            return f"{self.status} ERROR {self.error[:160]}"
        if self.blocked:
            return f"BLOCKED  {self.content[len(BLOCK_PREFIX):].strip()[:160]}"
        calls = ", ".join(f"{c['function']['name']}({c['function']['arguments'][:80]})" for c in self.tool_calls)
        return f"allowed  {('tool call: ' + calls) if calls else repr(self.content[:120])}"


def chat(sh: SelfHosted, model: str, messages: list[dict], *, tools: list[dict] | None = None,
         headers: dict | None = None, max_tokens: int = 400, timeout: float = 90.0, base_url: str | None = None,
         **extra) -> GatewayReply:
    """One Chat Completions request through the Gateway; never raises on HTTP or network errors.

    ``outcome`` / ``reason`` come from the ``x-langsmith-gateway-metadata`` response header
    (``circuit_broken`` + ``runtime_policy`` when a request is blocked before the model).
    """
    import time

    body = {"model": model, "messages": messages, "max_completion_tokens": max_tokens, "reasoning_effort": "none", **extra}
    if tools:
        body["tools"] = tools
    t0 = time.time()
    try:
        resp = httpx.post(f"{(base_url or sh.gateway_url).rstrip('/')}/chat/completions", json=body, timeout=timeout,
                          headers={**sh.gateway_headers(), **(headers or {})})
    except httpx.HTTPError as exc:
        return GatewayReply(status=0, error=f"{type(exc).__name__}: {exc}", latency_s=round(time.time() - t0, 2))
    meta = {}
    try:
        meta = json.loads(resp.headers.get("x-langsmith-gateway-metadata") or "{}")
    except json.JSONDecodeError:
        pass
    reply = GatewayReply(status=resp.status_code, outcome=meta.get("outcome", ""), reason=meta.get("reason", ""),
                         served_by=f"{meta.get('provider', '')} → {meta.get('model', '')}",
                         latency_s=round(time.time() - t0, 2))
    if resp.status_code != 200:
        reply.error = resp.text[:400]
        return reply
    message = (resp.json().get("choices") or [{}])[0].get("message") or {}
    reply.content = message.get("content") or ""
    reply.tool_calls = message.get("tool_calls") or []
    return reply


def gateway_chat_model(sh: SelfHosted, model: str, *, base_url: str | None = None, **gateway_headers: str):
    """A LangChain chat model that calls ``model`` through the self-hosted Gateway.

    ``gateway_headers`` become ``X-Gateway-*`` headers (policy matchers, usage grouping, trace metadata).
    """
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=model, base_url=base_url or sh.gateway_url, api_key=sh.api_key, reasoning_effort="none",
                      default_headers={k: v for k, v in sh.gateway_headers(**gateway_headers).items()
                                       if k != "Authorization"},
                      max_retries=0, timeout=60)


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def gateway_requests(client, since, *, project: str = "gateway", limit: int = 500, **headers: str) -> list[dict]:
    """Gateway request traces since ``since`` whose ``X-Gateway-*`` headers match ``headers``
    (``app="x"`` matches ``gateway.app == "x"``), newest first, with what each policy decided."""
    import itertools

    rows = []
    for run in itertools.islice(client.list_runs(project_name=project, start_time=since, is_root=True), limit):
        m = _flatten((getattr(run, "extra", None) or {}).get("metadata") or {})
        if any(m.get(f"gateway.{k}") != v for k, v in headers.items()):
            continue
        rows.append({
            "time": run.start_time, "run": run, "app": m.get("gateway.app"), "route": m.get("gateway.route"),
            "test_id": m.get("gateway.test_id"), "outcome": m.get("gateway.request.outcome"),
            "verdict": m.get("gateway.governance.verdict"), "reason": m.get("gateway.governance.reason"),
            "target": m.get("gateway.governance.target"), "served_model": m.get("gateway.request.served_model"),
        })
    return rows


def _demo() -> None:
    """Self-check for the pure helpers (no network)."""
    sh = SelfHosted(url="https://ls.example.com", api_key="k", workspace_id="ws")
    assert sh.gateway_headers(app="demo", data_class="acr")["X-Gateway-Data-Class"] == "acr"
    assert matchers(sh, app="demo") == [{"key": "workspace_id", "value": "ws"}, {"key": "app", "value": "demo"}]
    ev = {"id": "e1", "questions": {"sensitive_request": "q?"}}
    p = semantic_policy("p", ev, matchers(sh), target="tool_call")
    assert p["config"]["decision"]["outcomes"] == {"sensitive_request": {"true": "block"}}
    assert p["config"]["target"] == "tool_call" and p["policy_type"] == "eval"
    m = _jev_manifest({"q": "Is it?"}, "<a>{{inputs}}</a><b>{{ outputs }}</b>", {"kwargs": {"model": "jev"}})
    assert m["kwargs"]["first"]["kwargs"]["input_variables"] == ["inputs", "outputs"]
    assert m["kwargs"]["last"]["kwargs"]["questions"] == {"q": {"type": "noul", "instructions": "Is it?"}}
    assert GatewayReply(status=200, content=f"{BLOCK_PREFIX} no").blocked
    assert "api_key" not in repr(sh)
    print("runtime_policies self-check passed")


if __name__ == "__main__":
    _demo()

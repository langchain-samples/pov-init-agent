"""Bypass controls: can an app or developer reach a model provider without the LLM Gateway?

Three checks, runnable from a notebook or as a CI / host gate (``python -m pov_agent.egress``):

  - ``egress_report``                — from THIS host, are provider APIs reachable on the network?
                                       PASS needs every provider host blocked and the Gateway host
                                       reachable. Run it inside the corporate network or a CI runner;
                                       on a laptop on the open internet it fails, as it should.
  - ``provider_credentials_in_env``  — does this process hold a provider credential? (Names and
                                       kinds only, never values.) With central keys, only LangSmith
                                       keys should be present.
  - ``scan_direct_provider_use``     — does the code reference provider endpoints or provider keys
                                       directly? The CI half of "no agent ships around the Gateway".

No request carries a credential: the reachability probe is an unauthenticated ``GET``.
"""

from __future__ import annotations

import json
import os
import re
import socket
import sys
from pathlib import Path

import httpx

PROVIDER_HOSTS = {
    "OpenAI": "api.openai.com",
    "Anthropic": "api.anthropic.com",
    "Google Gemini": "generativelanguage.googleapis.com",
    "Google Vertex AI": "us-central1-aiplatform.googleapis.com",
    "AWS Bedrock": "bedrock-runtime.us-east-1.amazonaws.com",
    "Mistral": "api.mistral.ai",
    "Cohere": "api.cohere.com",
    "Groq": "api.groq.com",
}

PROVIDER_KEY_ENV = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "AZURE_OPENAI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY",
                    "AWS_SECRET_ACCESS_KEY", "AWS_BEARER_TOKEN_BEDROCK", "MISTRAL_API_KEY", "COHERE_API_KEY",
                    "GROQ_API_KEY", "FIREWORKS_API_KEY", "TOGETHER_API_KEY", "XAI_API_KEY")
_PROVIDER_KEY_SHAPES = {
    "OpenAI key": re.compile(r"^sk-(?!ant-)(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{20,}$"),
    "Anthropic key": re.compile(r"^sk-ant-[A-Za-z0-9_-]{20,}$"),
    "Google key": re.compile(r"^AIza[A-Za-z0-9_-]{35}$"),
    "AWS secret": re.compile(r"^[A-Za-z0-9/+=]{40}$"),
}


def extra_provider_hosts() -> dict[str, str]:
    """Hosts from ``AZURE_OPENAI_ENDPOINT`` and ``EXTRA_PROVIDER_HOSTS`` (comma-separated)."""
    out = {}
    azure = os.environ.get("AZURE_OPENAI_ENDPOINT", "")
    if azure:
        out["Azure OpenAI"] = azure.split("//")[-1].split("/")[0]
    for i, host in enumerate(h.strip() for h in os.environ.get("EXTRA_PROVIDER_HOSTS", "").split(",") if h.strip()):
        out[f"extra-{i + 1}"] = host
    return out


def probe(host: str, timeout: float = 5.0) -> dict:
    """Is ``host`` reachable over HTTPS from here? (Honors HTTP(S)_PROXY like your apps do.)"""
    try:
        socket.getaddrinfo(host, 443)
    except socket.gaierror:
        return {"host": host, "reachable": False, "detail": "DNS does not resolve"}
    try:
        resp = httpx.get(f"https://{host}/", timeout=timeout, follow_redirects=False)
        return {"host": host, "reachable": True, "detail": f"HTTP {resp.status_code} from the host"}
    except httpx.ProxyError as exc:
        return {"host": host, "reachable": False, "detail": f"refused by proxy ({str(exc)[:60]})"}
    except httpx.ConnectTimeout:
        return {"host": host, "reachable": False, "detail": "connection timed out (dropped)"}
    except httpx.ConnectError as exc:
        return {"host": host, "reachable": False, "detail": f"connection refused / reset ({str(exc)[:60]})"}
    except httpx.HTTPError as exc:
        return {"host": host, "reachable": False, "detail": f"{type(exc).__name__}: {str(exc)[:60]}"}


def egress_report(gateway_host: str, providers: dict[str, str] | None = None, timeout: float = 5.0) -> dict:
    providers = {**PROVIDER_HOSTS, **extra_provider_hosts()} if providers is None else providers
    rows = [{"name": name, **probe(host, timeout)} for name, host in providers.items()]
    gateway = {"name": "LangSmith Gateway", **probe(gateway_host, timeout)}
    open_providers = [r["name"] for r in rows if r["reachable"]]
    return {"providers": rows, "gateway": gateway, "open_providers": open_providers,
            "passed": not open_providers and gateway["reachable"]}


def provider_credentials_in_env(env: dict | None = None) -> list[dict]:
    """Provider credentials this process could use to call a provider directly. Names and kinds only."""
    env = os.environ if env is None else env
    found = []
    for name, value in env.items():
        if not value or value.startswith("lsv2_"):
            continue
        kind = next((k for k, rx in _PROVIDER_KEY_SHAPES.items() if rx.match(value) and k != "AWS secret"), None)
        if name in PROVIDER_KEY_ENV or kind:
            found.append({"env_var": name, "kind": kind or "provider key (by name)"})
    return found


_CODE_PATTERNS = {
    "provider endpoint": re.compile("|".join(re.escape(h) for h in PROVIDER_HOSTS.values()) + r"|openai\.azure\.com"),
    "provider key variable": re.compile(r"\b(?:" + "|".join(PROVIDER_KEY_ENV) + r")\b"),
}


def scan_direct_provider_use(root: str | Path, exclude: tuple[str, ...] = ("egress.py",)) -> list[dict]:
    """Lines in ``.py`` / ``.ipynb`` source that reference a provider endpoint or provider key directly."""
    hits = []
    for path in sorted(Path(root).rglob("*")):
        if path.suffix not in (".py", ".ipynb") or path.name in exclude or ".venv" in path.parts:
            continue
        if path.suffix == ".ipynb":
            try:
                lines = [ln for c in json.loads(path.read_text()).get("cells", []) if c.get("cell_type") == "code"
                         for ln in "".join(c.get("source", [])).splitlines()]
            except (json.JSONDecodeError, OSError):
                continue
        else:
            lines = path.read_text(errors="ignore").splitlines()
        for i, line in enumerate(lines, 1):
            for label, rx in _CODE_PATTERNS.items():
                if rx.search(line):
                    hits.append({"file": str(path.relative_to(root)), "line": i, "kind": label, "code": line.strip()[:110]})
    return hits


def agent_has_redaction(agent) -> bool:
    """True if the compiled agent graph contains the Level 1 PII middleware nodes."""
    graph = agent.get_graph() if hasattr(agent, "get_graph") else agent
    return any(str(n).startswith("PIIMiddleware[") for n in graph.nodes)


def main() -> int:
    gateway = os.environ.get("LANGSMITH_GATEWAY_HOST") or os.environ.get("LANGSMITH_SH_URL", "gateway.smith.langchain.com")
    gateway = gateway.split("//")[-1].split("/")[0]
    report = egress_report(gateway)
    for r in [*report["providers"], report["gateway"]]:
        print(f"{r['name']:18s} {r['host']:42s} {'REACHABLE' if r['reachable'] else 'blocked':9s}  {r['detail']}")
    creds = provider_credentials_in_env()
    print("\nprovider credentials in env:", [c["env_var"] for c in creds] or "none")
    ok = report["passed"] and not creds
    print("\nEGRESS GATE:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

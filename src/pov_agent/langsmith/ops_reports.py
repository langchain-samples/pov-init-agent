"""Operational reporting over LangSmith traces: chargeback, volume, latency, errors,
anomalies, and export. Standard library only — no pandas required.

``fetch_runs`` flattens root runs into plain dicts (one per agent turn) with the
fields these reports need: timing, status, tokens, cost, and the attribution
metadata the agent stamps on every turn (``app``, ``cost_center``, ``channel``,
``end_user``) plus the model. Every other function is pure and works on those
rows, so the same reports run on any project, any time window, or an export.
"""

from __future__ import annotations

import csv
import math
import statistics
import time
from collections import defaultdict
from collections.abc import Callable, Iterable
from datetime import datetime, timedelta, timezone

ATTRIBUTION_KEYS = ("app", "cost_center", "channel", "end_user", "agent_version", "ls_model_name")


def _num(value) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def run_to_row(run) -> dict:
    meta = (getattr(run, "extra", None) or {}).get("metadata") or {}
    start, end = run.start_time, run.end_time
    return {
        "id": str(run.id),
        "name": run.name,
        "start_time": start,
        "latency_s": (end - start).total_seconds() if start and end else None,
        "status": getattr(run, "status", None) or ("error" if run.error else "success"),
        "error": run.error or "",
        "prompt_tokens": int(_num(getattr(run, "prompt_tokens", 0))),
        "completion_tokens": int(_num(getattr(run, "completion_tokens", 0))),
        "total_tokens": int(_num(getattr(run, "total_tokens", 0))),
        "total_cost": _num(getattr(run, "total_cost", 0)),
        "tags": list(run.tags or []),
        **{k: meta.get(k) for k in ATTRIBUTION_KEYS},
    }


def fetch_runs(client, project_name: str, *, since: datetime | None = None, filter: str | None = None,
               is_root: bool = True, limit: int = 1000) -> list[dict]:
    since = since or datetime.now(timezone.utc) - timedelta(hours=24)
    runs = client.list_runs(project_name=project_name, start_time=since, is_root=is_root, filter=filter, limit=limit)
    return [run_to_row(r) for r in runs]


# ── Attribution / chargeback ─────────────────────────────────────────────────
def chargeback(rows: Iterable[dict], by: str = "cost_center") -> list[dict]:
    """Runs, tokens, cost, and share of spend per value of ``by``, highest cost first."""
    totals: dict[str, dict] = defaultdict(lambda: {"runs": 0, "total_tokens": 0, "total_cost": 0.0, "errors": 0})
    for r in rows:
        t = totals[r.get(by) or "(unattributed)"]
        t["runs"] += 1
        t["total_tokens"] += r["total_tokens"]
        t["total_cost"] += r["total_cost"]
        t["errors"] += r["status"] == "error"
    grand = sum(t["total_cost"] for t in totals.values()) or 1.0
    out = [{by: k, **v, "total_cost": round(v["total_cost"], 6), "cost_share": round(v["total_cost"] / grand, 3),
            "cost_per_run": round(v["total_cost"] / max(v["runs"], 1), 6)} for k, v in totals.items()]
    return sorted(out, key=lambda x: x["total_cost"], reverse=True)


# ── Request volume over time ─────────────────────────────────────────────────
def bucket(ts: datetime, minutes: int) -> datetime:
    ts = ts.astimezone(timezone.utc)
    return ts.replace(minute=(ts.minute // minutes) * minutes if minutes < 60 else 0, second=0, microsecond=0)


def volume(rows: Iterable[dict], by: str = "app", minutes: int = 60, value: str | None = None) -> dict:
    """{bucket_start: {group: count (or sum of ``value``)}} — requests by app/user/model over time."""
    out: dict[datetime, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for r in rows:
        if r.get("start_time") is None:
            continue
        out[bucket(r["start_time"], minutes)][r.get(by) or "(none)"] += r[value] if value else 1
    return {k: dict(v) for k, v in sorted(out.items())}


# ── Latency ──────────────────────────────────────────────────────────────────
def percentiles(values: Iterable[float], ps: Iterable[int] = (50, 95, 99)) -> dict:
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return {f"p{p}": None for p in ps}
    out = {}
    for p in ps:
        k = (len(vals) - 1) * p / 100
        lo, hi = math.floor(k), math.ceil(k)
        out[f"p{p}"] = round(vals[lo] + (vals[hi] - vals[lo]) * (k - lo), 4)
    return out


def benchmark(fn: Callable[[], object], n: int, *, tracing: bool, warmup: int = 1) -> list[float]:
    """Wall-clock seconds for ``n`` calls of ``fn`` with LangSmith tracing on or off.

    Tracing is toggled with ``langsmith.tracing_context``, so the same process,
    model, and inputs are compared and only the tracing path differs.
    """
    from langsmith import tracing_context

    timings = []
    with tracing_context(enabled=tracing):
        for i in range(warmup + n):
            t0 = time.perf_counter()
            fn()
            if i >= warmup:
                timings.append(time.perf_counter() - t0)
    return timings


def overhead_report(on: list[float], off: list[float]) -> dict:
    p_on, p_off = percentiles(on), percentiles(off)
    return {
        "tracing_on": p_on, "tracing_off": p_off,
        "overhead_ms": {k: round((p_on[k] - p_off[k]) * 1000, 2) for k in p_on if p_on[k] is not None},
    }


# ── Errors and failures ──────────────────────────────────────────────────────
def classify_error(error: str) -> str:
    e = (error or "").lower()
    if not e:
        return "ok"
    if "timeout" in e or "timed out" in e:
        return "timeout"
    if "429" in e or "rate limit" in e or "ratelimit" in e:
        return "rate_limit"
    if "402" in e or "spend" in e:
        return "spend_cap"
    if "blocked by gateway" in e or "403" in e or "permission" in e:
        return "policy_block"
    if "401" in e or "unauthorized" in e or "api key" in e:
        return "auth"
    if "piidetection" in e or ("detected" in e and "instance" in e):
        return "dlp_block"
    if "model" in e and any(s in e for s in ("404", "not found", "does not exist", "model_not_found")):
        return "model_error"
    if "recursion" in e:
        return "recursion_limit"
    if any(s in e for s in ("500", "502", "503", "504", "internal server", "overloaded")):
        return "provider_error"
    return "other"


def error_summary(rows: Iterable[dict]) -> dict:
    rows = list(rows)
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        counts[classify_error(r["error"])] += 1
    errors = sum(v for k, v in counts.items() if k != "ok")
    return {"runs": len(rows), "errors": errors, "error_rate": round(errors / max(len(rows), 1), 3),
            "by_type": dict(sorted(counts.items(), key=lambda kv: -kv[1]))}


# ── Usage anomalies ──────────────────────────────────────────────────────────
def detect_spikes(series: dict, *, z: float = 3.0, min_baseline: int = 3, floor: float = 0.0) -> list[dict]:
    """Flag buckets whose value exceeds the trailing mean by ``z`` standard deviations.

    ``series`` is {bucket: value} (e.g. tokens or cost per hour). Each bucket is
    compared only to the buckets before it, as an alert would be.
    """
    items = sorted(series.items())
    flagged = []
    for i, (when, value) in enumerate(items):
        history = [v for _, v in items[:i]]
        if len(history) < min_baseline:
            continue
        mean = statistics.fmean(history)
        stdev = statistics.pstdev(history) or max(mean * 0.1, 1e-9)
        score = (value - mean) / stdev
        if score >= z and value > floor:
            flagged.append({"bucket": when, "value": value, "baseline_mean": round(mean, 4), "z": round(score, 2)})
    return flagged


def totals_by_bucket(rows: Iterable[dict], value: str = "total_tokens", minutes: int = 60) -> dict:
    out: dict[datetime, float] = defaultdict(float)
    for r in rows:
        if r.get("start_time") is not None:
            out[bucket(r["start_time"], minutes)] += r[value]
    return dict(sorted(out.items()))


# ── Export ───────────────────────────────────────────────────────────────────
def write_csv(rows: Iterable[dict], path: str, fields: list[str] | None = None) -> str:
    rows = list(rows)
    fields = fields or (list(rows[0].keys()) if rows else [])
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in r.items()})
    return path


def _demo() -> None:
    now = datetime(2026, 11, 9, 12, 0, tzinfo=timezone.utc)
    rows = [
        {"start_time": now + timedelta(minutes=i), "total_tokens": 100, "total_cost": 0.001, "status": "success",
         "error": "", "cost_center": "support-voice" if i % 2 else "support-chat", "app": "support-agent",
         "latency_s": 1.0 + i / 10}
        for i in range(10)
    ]
    rows.append({**rows[0], "status": "error", "error": "Error code: 429 - request blocked by gateway policies"})
    cb = chargeback(rows)
    assert {r["cost_center"] for r in cb} == {"support-voice", "support-chat"}
    assert abs(sum(r["cost_share"] for r in cb) - 1.0) < 0.01
    assert error_summary(rows)["by_type"]["rate_limit"] == 1
    assert percentiles([1, 2, 3, 4, 5])["p50"] == 3
    series = {now + timedelta(hours=h): v for h, v in enumerate([100, 110, 95, 105, 1000])}
    assert [s["value"] for s in detect_spikes(series)] == [1000]
    vol = volume(rows, by="cost_center", minutes=60)
    assert sum(vol[bucket(now, 60)].values()) == 11
    print("ops_reports self-check passed")


if __name__ == "__main__":
    _demo()

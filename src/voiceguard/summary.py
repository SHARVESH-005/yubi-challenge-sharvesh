"""Aggregate verdicts into the dashboard summary (counts over UNIQUE calls)."""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Iterable

from .schema import SEVERITIES, STATUSES, VIOLATION

AUDITED = ("PASS", "VIOLATION", "REVIEW")


def summarise(verdicts: Iterable[dict[str, Any]], policy_meta: dict[str, dict[str, str]]) -> dict[str, Any]:
    status: Counter = Counter()
    by_policy: Counter = Counter()
    by_layer: Counter = Counter()
    by_sev: Counter = Counter()
    by_source: Counter = Counter()
    groups: dict[str, dict[str, Counter]] = {"agent_id": defaultdict(Counter),
                                             "campaign": defaultdict(Counter),
                                             "language": defaultdict(Counter)}
    judge_rejected: Counter = Counter()
    dismissed: Counter = Counter()
    invalid_reasons: Counter = Counter()
    for v in verdicts:
        status[v["status"]] += 1
        if v["status"] == "INVALID":
            invalid_reasons[v.get("error", "?").split(":")[0]] += 1
        if v["status"] not in AUDITED:
            continue
        by_layer[v["route"]["layer"]] += 1
        for p in v["violated_policies"]:
            by_policy[p] += 1
        for f in v["findings"]:
            by_source[f["source"]] += 1
        for f in v.get("dismissed", []):
            dismissed[f["policy_id"]] += 1
        for r in v.get("judge", {}).get("rejected", []):
            judge_rejected[r["reason"]] += 1
        if v["status"] == VIOLATION:
            by_sev[v["max_severity"]] += 1
        for g, table in groups.items():
            key = (v.get("metadata") or {}).get(g, "unknown")
            table[key]["calls"] += 1
            table[key]["violations"] += v["status"] == VIOLATION
    audited = sum(status[s] for s in AUDITED)
    return {
        "records": sum(status.values()),
        "unique_calls_audited": audited,
        "by_status": {s: status.get(s, 0) for s in STATUSES},
        "violation_rate": round(status[VIOLATION] / audited, 4) if audited else 0.0,
        "calls_by_max_severity": {s: by_sev.get(s, 0) for s in reversed(SEVERITIES)},
        "calls_by_policy": [
            {"policy_id": p, "calls": by_policy.get(p, 0), **policy_meta.get(p, {})}
            for p in sorted(policy_meta, key=lambda x: (-by_policy.get(x, 0), x))],
        "by_layer": dict(sorted(by_layer.items())),
        "findings_by_source": dict(sorted(by_source.items())),
        "judge_dismissed_by_policy": dict(sorted(dismissed.items())),
        "judge_rejected_items": dict(sorted(judge_rejected.items())),
        "invalid_reasons": dict(sorted(invalid_reasons.items())),
        "groups": {g: {k: {"calls": c["calls"], "violations": c["violations"],
                           "rate": round(c["violations"] / c["calls"], 4)}
                       for k, c in sorted(t.items())} for g, t in groups.items()},
    }

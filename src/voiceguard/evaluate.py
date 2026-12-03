"""Call-level precision / recall / F1 per policy against labelled data.

Unit of evaluation: (call, policy). A policy counts as predicted for a call if
any final finding names it. Labels are a set of policy ids per call (empty =
safe call). REVIEW verdicts count as "flagged" in the binary call-level
metric, because they go to a human queue.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .schema import REVIEW, VIOLATION


def load_labels(path: str | Path) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                out[rec["call_id"]] = set(rec["labels"])
    return out


def _prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f1 = 2 * p * r / (p + r) if p and r else (0.0 if (p is not None and r is not None) else None)
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": None if p is None else round(p, 4),
            "recall": None if r is None else round(r, 4),
            "f1": None if f1 is None else round(f1, 4)}


def evaluate(verdicts: list[dict[str, Any]], labels: dict[str, set[str]],
             policy_ids: list[str]) -> dict[str, Any]:
    preds = {v["call_id"]: set(v["violated_policies"]) for v in verdicts
             if v["status"] in ("PASS", VIOLATION, REVIEW)}
    flagged = {v["call_id"] for v in verdicts if v["status"] in (VIOLATION, REVIEW)}
    missing = sorted(set(labels) - set(preds))
    per: dict[str, Any] = {}
    tot_tp = tot_fp = tot_fn = 0
    for pid in policy_ids:
        tp = sum(1 for c in labels if pid in labels[c] and pid in preds.get(c, set()))
        fp = sum(1 for c in labels if pid not in labels[c] and pid in preds.get(c, set()))
        fn = sum(1 for c in labels if pid in labels[c] and pid not in preds.get(c, set()))
        per[pid] = {**_prf(tp, fp, fn), "support": tp + fn}
        tot_tp, tot_fp, tot_fn = tot_tp + tp, tot_fp + fp, tot_fn + fn
    scored = [m for m in per.values() if m["support"] > 0]
    macro_f1 = round(sum(m["f1"] or 0 for m in scored) / len(scored), 4) if scored else None
    b_tp = sum(1 for c in labels if labels[c] and c in flagged)
    b_fp = sum(1 for c in labels if not labels[c] and c in flagged)
    b_fn = sum(1 for c in labels if labels[c] and c not in flagged)
    errors = []
    for c in sorted(labels):
        p = preds.get(c, set())
        fp, fn = sorted(p - labels[c]), sorted(labels[c] - p)
        if fp or fn:
            errors.append({"call_id": c, "false_positive": fp, "false_negative": fn})
    return {
        "calls": len(labels),
        "violating_calls": sum(1 for c in labels if labels[c]),
        "per_policy": per,
        "micro": _prf(tot_tp, tot_fp, tot_fn),
        "macro_f1": macro_f1,
        "call_level": _prf(b_tp, b_fp, b_fn),
        "errors": errors,
        "unlabelled_or_missing": missing,
    }

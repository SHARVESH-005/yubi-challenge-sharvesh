"""End-to-end audit: ingest -> rules (process pool) -> route -> judge (thread
pool) -> merge -> verdict, in bounded batches, emitted in input order.

Ledger invariants checked at the end of every run (``Ledger.reconcile``):
  L1 one verdict per non-blank input record (count and index set both match)
  L2 status counts sum to the record count
  L3 every unique valid call_id is audited exactly once; duplicates are
     counted separately and never contribute to violation metrics
A failed reconciliation raises - a run that cannot account for every call
must not produce a report.

Determinism: verdicts contain no timings or wall-clock values; ordering is by
input index regardless of which worker finished first. Timings go to stats.
"""
from __future__ import annotations

import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

import yaml

from .engine import RuleResult, run_rules
from .ingest import DEFAULT_ALIASES, Deduper, Parsed, parse_record
from .judges import Judge, JudgeError, JudgeResponse, build_request
from .merge import merge
from .policy import PolicySet, load_policies
from .router import in_sample, route
from .schema import (DUPLICATE, INVALID, PASS, REVIEW, SEV_RANK, STATUSES, VIOLATION, Call,
                     Finding, max_severity)


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


# ---------------------------------------------------------------- rule workers
_WORKER_POLICIES: PolicySet | None = None


def _init_worker(policy_path: str) -> None:
    global _WORKER_POLICIES
    _WORKER_POLICIES = load_policies(policy_path)


def _rules_task(call: Call) -> tuple[RuleResult, float]:
    assert _WORKER_POLICIES is not None
    t0 = time.perf_counter()
    rr, _ = run_rules(call, _WORKER_POLICIES)
    return rr, (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------- bookkeeping
@dataclass
class RunStats:
    records: int = 0
    blank_lines: int = 0
    routed: int = 0
    shadow_sampled: int = 0
    shadow_clean: int = 0          # sampled calls on which rules found nothing
    shadow_judge_found: int = 0    # ...where the judge then added a violation
    judge_calls: int = 0
    judge_errors: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    rule_ms: list[float] = field(default_factory=list)
    judge_ms: list[float] = field(default_factory=list)
    call_ms: list[float] = field(default_factory=list)   # rules + judge for that call
    wall_s: float = 0.0


@dataclass
class Ledger:
    indices: set[int] = field(default_factory=set)
    status: Counter = field(default_factory=Counter)
    audited_ids: Counter = field(default_factory=Counter)

    def record(self, v: dict[str, Any]) -> None:
        idx = v["record_index"]
        if idx in self.indices:
            raise AssertionError(f"record {idx} received a second verdict")
        self.indices.add(idx)
        self.status[v["status"]] += 1
        if v["status"] in (PASS, VIOLATION, REVIEW):
            self.audited_ids[v["call_id"]] += 1

    def reconcile(self, n_records: int) -> dict[str, Any]:
        problems = []
        if len(self.indices) != n_records or self.indices != set(range(n_records)):
            problems.append(f"L1: {len(self.indices)} verdicts for {n_records} records")
        if sum(self.status.values()) != n_records:
            problems.append("L2: status counts do not sum to record count")
        multi = [c for c, n in self.audited_ids.items() if n != 1]
        if multi:
            problems.append(f"L3: call_ids audited more than once: {multi[:5]}")
        if problems:
            raise AssertionError("ledger reconciliation failed: " + "; ".join(problems))
        return {"ok": True, "records_in": n_records, "verdicts_out": len(self.indices),
                "unique_calls_audited": len(self.audited_ids),
                "by_status": {s: self.status.get(s, 0) for s in STATUSES}}


# ---------------------------------------------------------------- verdicts
def decide_status(findings: list[Finding], judge_failed: bool, uncertain: bool,
                  min_severity: str) -> str:
    if any(SEV_RANK[f.severity] >= SEV_RANK[min_severity] for f in findings):
        return VIOLATION
    if judge_failed or uncertain:
        return REVIEW            # fail closed: never PASS a call the judge could not clear
    return PASS


def _verdict(p: Parsed, policies: PolicySet, status: str, **kw: Any) -> dict[str, Any]:
    findings: list[Finding] = kw.get("findings", [])
    v: dict[str, Any] = {
        "record_index": p.index,
        "call_id": p.call_id,
        "status": status,
        "max_severity": max_severity(findings),
        "violated_policies": sorted({f.policy_id for f in findings}),
        "findings": [f.to_dict() for f in findings],
    }
    if kw.get("dismissed"):
        v["dismissed"] = [f.to_dict() for f in kw["dismissed"]]
    if p.call is not None:
        v["metadata"] = {k: p.call.metadata.get(k) for k in ("agent_id", "campaign", "language")
                         if k in p.call.metadata}
    v["route"] = kw.get("route", {"layer": "ingest"})
    if kw.get("judge"):
        v["judge"] = kw["judge"]
    if p.error:
        v["error"] = p.error
    if p.duplicate_of is not None:
        v["duplicate_of"] = p.duplicate_of
    v["policy_version"] = f"{policies.version}@{policies.digest}"
    return v


class Auditor:
    def __init__(self, policy_path: str | Path, cfg: dict[str, Any], judge: Judge | None,
                 workers: int | None = None):
        self.policy_path = str(policy_path)
        self.policies = load_policies(policy_path)
        self.cfg = cfg
        self.judge = judge
        ex = cfg.get("execution", {})
        w = workers if workers is not None else ex.get("workers", "auto")
        self.workers = (os.cpu_count() or 1) if w in ("auto", None) else max(1, int(w))
        self.batch_size = int(ex.get("batch_size", 2000))
        r = cfg.get("routing", {})
        self.conf_thr = float(r.get("confidence_threshold", 0.85))
        self.risk_thr = float(r.get("risk_threshold", 2))
        self.sample_rate = float(r.get("shadow_sample_rate", 0.0))
        self.min_sev = cfg.get("violation_min_severity", "medium")
        if self.min_sev not in SEV_RANK:
            raise ValueError(f"violation_min_severity must be one of {list(SEV_RANK)}")
        self.judge_conc = int(cfg.get("judge", {}).get("concurrency", 16))
        self.aliases = cfg.get("speaker_aliases") or DEFAULT_ALIASES
        self.stats = RunStats()
        self.ledger = Ledger()

    # -- public
    def run(self, lines: Iterable[str]) -> Iterator[dict[str, Any]]:
        t0 = time.perf_counter()
        dedup = Deduper()
        pool = (ProcessPoolExecutor(self.workers, initializer=_init_worker,
                                    initargs=(self.policy_path,))
                if self.workers > 1 else None)
        if pool is None:
            _init_worker(self.policy_path)
        jpool = ThreadPoolExecutor(self.judge_conc) if self.judge else None
        try:
            batch: list[Parsed] = []
            for line in lines:
                if not line.strip():
                    self.stats.blank_lines += 1
                    continue
                batch.append(dedup.check(parse_record(line, self.stats.records, self.aliases)))
                self.stats.records += 1
                if len(batch) >= self.batch_size:
                    yield from self._process(batch, pool, jpool)
                    batch = []
            if batch:
                yield from self._process(batch, pool, jpool)
        finally:
            if pool:
                pool.shutdown()
            if jpool:
                jpool.shutdown()
        self.stats.wall_s = time.perf_counter() - t0

    def reconcile(self) -> dict[str, Any]:
        return self.ledger.reconcile(self.stats.records)

    # -- internals
    def _process(self, batch: list[Parsed], pool, jpool) -> Iterator[dict[str, Any]]:
        valid = [p for p in batch if p.call is not None]
        calls = [p.call for p in valid]
        if pool:
            results = list(pool.map(_rules_task, calls, chunksize=max(1, len(calls) // (self.workers * 4))))
        else:
            results = [_rules_task(c) for c in calls]
        rules = {p.index: rr for p, (rr, _) in zip(valid, results, strict=True)}
        rule_ms = {p.index: ms for p, (_, ms) in zip(valid, results, strict=True)}
        self.stats.rule_ms.extend(rule_ms.values())

        decisions = {p.index: route(rules[p.index], self.policies, self.conf_thr, self.risk_thr,
                                    in_sample(p.call_id or "", self.sample_rate))
                     for p in valid}
        routed = [p for p in valid if decisions[p.index].routed]
        self.stats.routed += len(routed)

        judged: dict[int, tuple[Any, JudgeResponse | None, str | None, float]] = {}
        if self.judge and routed:
            futs = {}
            for p in routed:
                assert p.call is not None
                req = build_request(p.call, decisions[p.index].to_review, self.policies)
                futs[p.index] = (req, jpool.submit(self._judge_one, req))
            for i, (req, fut) in futs.items():
                resp, err, ms = fut.result()
                judged[i] = (req, resp, err, ms)

        for p in batch:
            v = self._finalise(p, rules, decisions, judged, rule_ms)
            self.ledger.record(v)
            yield v

    def _judge_one(self, req) -> tuple[JudgeResponse | None, str | None, float]:
        t0 = time.perf_counter()
        try:
            resp = self.judge.review(req)
            return resp, None, (time.perf_counter() - t0) * 1000.0
        except JudgeError as e:
            return None, str(e), (time.perf_counter() - t0) * 1000.0

    def _finalise(self, p: Parsed, rules, decisions, judged, rule_ms) -> dict[str, Any]:
        if p.duplicate_of is not None:
            return _verdict(p, self.policies, DUPLICATE)
        if p.call is None:
            return _verdict(p, self.policies, INVALID)
        rr = rules[p.index]
        dec = decisions[p.index]
        route_info: dict[str, Any] = {"layer": "rules", "reasons": dec.reasons,
                                      "risk_score": rr.risk_score}
        judge_info = None
        failed = uncertain = False
        resp = req = None
        call_ms = rule_ms[p.index]
        if dec.routed and self.judge is not None:
            req, resp, err, jms = judged[p.index]
            call_ms += jms
            self.stats.judge_calls += 1
            self.stats.judge_ms.append(jms)
            route_info["layer"] = "judge"
            judge_info = {"provider": self.judge.provider, "model": self.judge.model,
                          "outcome": "error" if err else "ok"}
            if err:
                failed = True
                self.stats.judge_errors += 1
                judge_info["error"] = err
            else:
                assert resp is not None
                uncertain = resp.uncertain
                self.stats.input_tokens += resp.input_tokens
                self.stats.output_tokens += resp.output_tokens
        self.stats.call_ms.append(call_ms)
        m = merge(rr.findings, resp, req, self.policies)
        if "shadow_sample" in dec.reasons:
            self.stats.shadow_sampled += 1
            if not rr.findings and resp is not None:
                self.stats.shadow_clean += 1
                if any(f.source == "judge" for f in m.findings):
                    self.stats.shadow_judge_found += 1
        if judge_info is not None and m.rejected:
            judge_info["rejected"] = m.rejected
        if uncertain and judge_info is not None:
            judge_info["uncertain"] = True
        status = decide_status(m.findings, failed, uncertain, self.min_sev)
        return _verdict(p, self.policies, status, findings=m.findings, dismissed=m.dismissed,
                        route=route_info, judge=judge_info)


def write_jsonl(verdicts: Iterable[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # newline="\n": byte-identical output on every OS (text mode would write CRLF on Windows).
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for v in verdicts:
            fh.write(json.dumps(v, ensure_ascii=False, separators=(",", ":")) + "\n")

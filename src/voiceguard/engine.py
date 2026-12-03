"""Layer 1: run every applicable policy's detector on a call (cheap, deterministic).

Output is a ``RuleResult``: findings in a canonical order with deterministic
ids, plus a risk score from routing signals. The routing decision itself is in
``router.py`` so it can be tested as a pure function.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .context import CallContext
from .policy import PolicySet
from .schema import Call, Finding

MAX_FINDINGS_PER_POLICY = 5


@dataclass
class RuleResult:
    findings: list[Finding]
    risk_score: float
    risk_reasons: list[str] = field(default_factory=list)


def run_rules(call: Call, policies: PolicySet) -> tuple[RuleResult, CallContext]:
    ctx = CallContext(call)
    findings: list[Finding] = []
    for pol in policies.policies:
        if not pol.applies(call):
            continue
        hits = pol.detector.run(ctx)
        # canonical order: by first evidence position, then message
        hits.sort(key=lambda h: ((h.evidence[0].turn, h.evidence[0].start) if h.evidence
                                 else (-1, -1), h.message))
        for h in hits[:MAX_FINDINGS_PER_POLICY]:
            findings.append(Finding(policy_id=pol.id, severity=pol.severity, source="rule",
                                    detector=pol.detector.kind, confidence=h.confidence,
                                    message=h.message, evidence=h.evidence))
    for k, f in enumerate(findings):
        f.finding_id = f"r{k}"

    score = 0.0
    reasons: list[str] = []
    for sig in policies.routing_signals:
        if sig.pattern.search(ctx.channel(sig.speaker).text):
            score += sig.weight
            reasons.append(sig.name)
    return RuleResult(findings, score, reasons), ctx

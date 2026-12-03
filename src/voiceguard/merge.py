"""Combine rule findings with a judge response. Pure function; the safety core.

Guarantees (each is a property test in tests/test_invariants.py):

M1  Critical floor   - a rule finding with severity ``critical`` is always in
                       the output, unchanged, whatever the judge says.
M2  Policy-owned severity - every output finding's severity equals its
                       policy's configured severity; the judge cannot set it.
M3  Dismissal is opt-in - a rule finding is dropped only if (i) it was sent
                       for review, (ii) its policy has judge_may_dismiss, and
                       (iii) it is not critical.
M4  Grounded additions - a judge-added finding must name a known, applicable
                       policy and quote text that exists verbatim in the cited
                       turn, spoken by the speaker that policy governs.
                       Anything else is rejected and logged, never silently used.
M5  Monotone without a judge - no response (judge off or failed) == rule findings.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .judges.base import JudgeRequest, JudgeResponse
from .policy import PolicySet
from .schema import Finding, Span

JUDGE_FINDING_CONFIDENCE = 0.7
MIN_QUOTE_CHARS = 3


@dataclass
class MergeResult:
    findings: list[Finding]
    dismissed: list[Finding] = field(default_factory=list)
    rejected: list[dict[str, Any]] = field(default_factory=list)


def merge(rule_findings: list[Finding], resp: JudgeResponse | None, req: JudgeRequest | None,
          policies: PolicySet) -> MergeResult:
    if resp is None or req is None:
        return MergeResult(list(rule_findings))
    pols = policies.by_id()
    reviewed = {f.finding_id for f in req.findings}
    out = MergeResult([])

    for f in rule_findings:
        decision = resp.reviews.get(f.finding_id)
        pol = pols[f.policy_id]
        if decision and decision[0] == "dismiss":
            allowed = (f.finding_id in reviewed and pol.judge_may_dismiss
                       and f.severity != "critical")
            if allowed:
                f.rationale = decision[1]
                out.dismissed.append(f)
                continue
            out.rejected.append({"finding_id": f.finding_id, "reason": "dismissal_not_permitted"})
        elif decision:
            f.rationale = decision[1]
        out.findings.append(f)

    turns = req.call.turns
    for k, a in enumerate(resp.additions):
        pid = a.get("policy_id")
        pol = pols.get(pid) if isinstance(pid, str) else None
        ti = a.get("turn_index")
        quote = a.get("quote")
        reason = None
        if pol is None:
            reason = "unknown_policy"
        elif not pol.applies(req.call):
            reason = "policy_not_applicable"
        elif not isinstance(ti, int) or isinstance(ti, bool) or not 0 <= ti < len(turns):
            reason = "bad_turn_index"
        elif not isinstance(quote, str) or len(quote.strip()) < MIN_QUOTE_CHARS:
            reason = "quote_too_short"
        elif pol.detector.speaker not in ("any", turns[ti].speaker):
            reason = "wrong_speaker"
        elif quote not in req.redacted_turns[ti]:
            reason = "quote_not_found"
        if reason:
            out.rejected.append({"addition": k, "policy_id": pid, "reason": reason})
            continue
        assert pol is not None and isinstance(ti, int) and isinstance(quote, str)
        start = req.redacted_turns[ti].index(quote)
        span = Span(ti, start, start + len(quote), quote)
        if any(g.policy_id == pid and any(s.turn == ti and s.start < span.end and span.start < s.end
                                          for s in g.evidence) for g in out.findings):
            continue                                    # duplicate of an existing finding
        out.findings.append(Finding(policy_id=pol.id, severity=pol.severity, source="judge",
                                    detector="llm_judge", confidence=JUDGE_FINDING_CONFIDENCE,
                                    message="added by judge", evidence=[span],
                                    finding_id=f"j{k}",
                                    rationale=str(a.get("rationale", ""))[:300]))
    return out

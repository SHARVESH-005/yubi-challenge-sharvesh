"""Decide which calls go to the (expensive) judge. Pure function.

A call is routed when
  (a) it has a finding whose policy asks for judge confirmation, or whose
      confidence is below ``confidence_threshold``; or
  (b) it has no such finding but its routing-signal risk score reaches
      ``risk_threshold`` (an *uncertain* call - rules found nothing, yet it
      talks about returns, waivers, prompts, ...).
Calls whose only findings are high-confidence deterministic ones (e.g. a
checksum-valid card number) are final at layer 1 and never cost an LLM call.
"""
from __future__ import annotations

from dataclasses import dataclass

from .engine import RuleResult
from .policy import PolicySet
from .schema import Finding


@dataclass
class RouteDecision:
    routed: bool
    reasons: list[str]
    to_review: list[Finding]


def route(rule: RuleResult, policies: PolicySet, confidence_threshold: float,
          risk_threshold: float) -> RouteDecision:
    pols = policies.by_id()
    to_review = [f for f in rule.findings
                 if pols[f.policy_id].route_to_judge or f.confidence < confidence_threshold]
    reasons: list[str] = []
    if to_review:
        reasons.append("confirm:" + ",".join(sorted({f.policy_id for f in to_review})))
    if rule.risk_score >= risk_threshold:
        reasons.append(f"risk:{rule.risk_score:g}:" + ",".join(rule.risk_reasons))
    return RouteDecision(bool(reasons), reasons, to_review)

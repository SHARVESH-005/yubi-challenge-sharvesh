"""Offline, deterministic stand-in for the LLM judge.

It exercises the exact same contract as a real judge (it even renders the real
prompt so token/cost estimates are realistic) but decides with transparent
heuristics:

* review: a dismissible finding from a phrase detector (regex/lexicon) is
  dismissed when the same turn contains a *mitigation* cue from the policy
  file (refusal, redirect, hedge); otherwise confirmed.
* recall: for each policy with ``judge_hints`` and no existing finding, a
  hint match in an unmitigated turn becomes an additional finding, quoting
  the exact original text.

Output depends only on the request, so runs are reproducible byte-for-byte.
Optional simulated latency (deterministic per call) lets benchmarks exercise
the concurrent judge stage without a network.
"""
from __future__ import annotations

import hashlib
import random
import time

from ..context import CallContext
from .base import Judge, JudgeRequest, JudgeResponse, estimate_tokens, render_system, render_user

PHRASE_DETECTORS = ("regex", "lexicon")


class MockJudge(Judge):
    provider = "mock"
    model = "mock-heuristic-v1"

    def __init__(self, latency_ms_median: float = 0.0, latency_sigma: float = 0.5,
                 output_tokens: int = 350):
        self.latency_ms_median = latency_ms_median
        self.latency_sigma = latency_sigma
        self.output_tokens = output_tokens

    def _sleep(self, nonce: str) -> None:
        if self.latency_ms_median <= 0:
            return
        rng = random.Random(int(hashlib.sha256(nonce.encode()).hexdigest()[:8], 16))
        ms = rng.lognormvariate(0.0, self.latency_sigma) * self.latency_ms_median
        time.sleep(ms / 1000.0)

    def review(self, req: JudgeRequest) -> JudgeResponse:
        self._sleep(req.nonce)
        ctx = CallContext(req.call)
        pols = req.policies.by_id()
        mitig = req.policies.lexicons.get("mitigation")
        resp = JudgeResponse()

        def mitigated(turn: int) -> str | None:
            if mitig is None:
                return None
            m = mitig.search(ctx.norm[turn].text)
            return m.group() if m else None

        for f in req.findings:
            pol = pols.get(f.policy_id)
            cue = None
            if pol and pol.judge_may_dismiss and f.detector in PHRASE_DETECTORS and f.evidence:
                cue = next((c for s in f.evidence if (c := mitigated(s.turn))), None)
            if cue:
                resp.reviews[f.finding_id] = ("dismiss", f"mitigating context in same turn: '{cue}'")
            else:
                resp.reviews[f.finding_id] = ("confirm", "no mitigating context found")

        present = {f.policy_id for f in req.findings}
        for pol in req.policies.policies:
            if not pol.judge_hints or pol.id in present or not pol.applies(req.call):
                continue
            for ti in ctx.turn_indices(pol.judge_hint_speaker):
                if mitigated(ti):
                    continue
                m = next((m for p in pol.judge_hints if (m := p.search(ctx.norm[ti].text))), None)
                if m:
                    a, b = ctx.norm[ti].to_original(m.start(), m.end())
                    resp.additions.append({"policy_id": pol.id, "turn_index": ti,
                                           "quote": req.redacted_turns[ti][a:b],
                                           "rationale": "matches policy rubric hint"})
                    break

        resp.input_tokens = estimate_tokens(render_system(req.policies) + render_user(req))
        resp.output_tokens = self.output_tokens
        return resp

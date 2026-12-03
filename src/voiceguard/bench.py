"""Benchmarks: throughput, latency percentiles, routing fraction, cost and
capacity projection for 100k calls/day (and 10x).

Everything runs offline. The judge stage uses the mock judge with simulated,
deterministic lognormal latency, so the concurrency machinery is measured
without a network; real LLM latency must be substituted in production.
"""
from __future__ import annotations

import json
import math
import os
import platform
import resource
import statistics
import time
from pathlib import Path
from typing import Any

import yaml

from .generator import generate
from .judges import MockJudge
from .pipeline import Auditor

DAY_S = 86_400


def pct(values: list[float], q: float) -> float:
    """Nearest-rank percentile (no interpolation)."""
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, min(len(s) - 1, math.ceil(q / 100 * len(s)) - 1))
    return round(s[k], 3)


def lat(values: list[float]) -> dict[str, float]:
    return {"p50_ms": pct(values, 50), "p95_ms": pct(values, 95), "p99_ms": pct(values, 99),
            "max_ms": round(max(values), 3) if values else 0.0,
            "mean_ms": round(statistics.fmean(values), 3) if values else 0.0}


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def run_bench(policy_path: str, cfg: dict[str, Any], pricing_path: str, n: int = 20_000,
              seed: int = 2026, judge_sample: int = 400, judge_latency_ms: float = 600.0,
              daily_calls: int = 100_000, peak_factor: float = 5.0,
              prod_violation_rate: float = 0.05) -> dict[str, Any]:
    t0 = time.perf_counter()
    lines = [json.dumps(c, ensure_ascii=False) for c, _ in generate(n, seed=seed)]
    gen_s = time.perf_counter() - t0
    cpus = os.cpu_count() or 1

    # ---- Layer 1 throughput: single process and all cores (judge off) --------------
    rules: dict[str, Any] = {}
    routed_fraction = 0.0
    for workers in sorted({1, cpus}):
        a = Auditor(policy_path, cfg, judge=None, workers=workers)
        t = time.perf_counter()
        count = sum(1 for _ in a.run(lines))
        wall = time.perf_counter() - t
        a.reconcile()
        rules[f"workers_{workers}"] = {"calls": count, "wall_s": round(wall, 3),
                                       "calls_per_s": round(count / wall, 1),
                                       "per_call": lat(a.stats.rule_ms)}
        routed_fraction = a.stats.routed / max(1, a.stats.records)

    # ---- Layer 2: judge stage on a sample of routed calls, simulated latency -------
    probe = Auditor(policy_path, {**cfg, "execution": {"batch_size": 500}}, judge=None, workers=1)
    routed_lines = []
    for line, v in zip(lines, probe.run(lines)):  # noqa: B905 - early break by design
        if v["route"].get("reasons"):
            routed_lines.append(line)
            if len(routed_lines) >= judge_sample:
                break
    judge_runs: dict[str, Any] = {}
    tokens_in = judged = 0
    for conc in (16, 64):
        jcfg = {**cfg, "judge": {**cfg.get("judge", {}), "concurrency": conc}}
        a = Auditor(policy_path, jcfg, judge=MockJudge(latency_ms_median=judge_latency_ms),
                    workers=1)
        t = time.perf_counter()
        sum(1 for _ in a.run(routed_lines))
        wall = time.perf_counter() - t
        a.reconcile()
        judge_runs[f"concurrency_{conc}"] = {
            "calls": len(routed_lines), "wall_s": round(wall, 3),
            "judged_calls_per_s": round(len(routed_lines) / wall, 2),
            "judge_latency": lat(a.stats.judge_ms), "end_to_end_latency": lat(a.stats.call_ms)}
        tokens_in, judged = a.stats.input_tokens, a.stats.judge_calls

    # ---- Routing fraction on a production-like mix ---------------------------------
    # The benchmark corpus is a stress mix (35% of calls violate). Production
    # traffic is mostly clean, so cost is projected on both.
    prod_lines = [json.dumps(c, ensure_ascii=False)
                  for c, _ in generate(min(n, 10_000), seed=seed + 1, violation_rate=prod_violation_rate)]
    pa = Auditor(policy_path, cfg, judge=None, workers=cpus)
    sum(1 for _ in pa.run(prod_lines))
    pa.reconcile()
    prod_routed = pa.stats.routed / max(1, pa.stats.records)

    # ---- Projection ----------------------------------------------------------------
    pricing = yaml.safe_load(Path(pricing_path).read_text())
    avg_in = tokens_in / max(1, judged)
    avg_out = float(pricing.get("assumed_output_tokens", 350))
    best_tput = max(r["calls_per_s"] for r in rules.values())
    per_core = rules["workers_1"]["calls_per_s"]
    p95_judge_s = judge_runs["concurrency_64"]["judge_latency"]["p95_ms"] / 1000
    proj = {}
    def cost(judged: float) -> dict[str, float]:
        return {m: round(judged * (avg_in * p["input"] + avg_out * p["output"]) / 1e6, 2)
                for m, p in pricing["models"].items()}

    for scale, daily in (("1x", daily_calls), ("10x", daily_calls * 10)):
        avg_rate = daily / DAY_S
        peak = avg_rate * peak_factor
        judged_day = daily * routed_fraction
        proj[scale] = {
            "calls_per_day": daily,
            "avg_calls_per_s": round(avg_rate, 2),
            "peak_calls_per_s": round(peak, 2),
            "rule_layer_cores_at_peak": round(peak / per_core, 3),
            "rule_layer_headroom_x": round(best_tput / peak, 1),
            "judged_calls_per_day": round(judged_day),
            "judge_in_flight_at_peak_p95": math.ceil(peak * routed_fraction * p95_judge_s),
            "judge_cost_usd_per_day": cost(judged_day),
            "judged_calls_per_day_production_mix": round(daily * prod_routed),
            "judge_cost_usd_per_day_production_mix": cost(daily * prod_routed),
            "judge_cost_usd_per_day_if_all_calls_judged": cost(daily),
        }
    return {
        "environment": {"cpu": _cpu_model(), "logical_cpus": cpus, "python": platform.python_version(),
                        "platform": platform.platform(),
                        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)},
        "data": {"generated_calls": n, "seed": seed, "generation_s": round(gen_s, 2),
                 "avg_turns": round(statistics.fmean(len(json.loads(x)["turns"]) for x in lines[:2000]), 1)},
        "routing": {"routed_fraction": round(routed_fraction, 4),
                    "stress_mix_violation_rate": 0.35,
                    "routed_fraction_production_mix": round(prod_routed, 4),
                    "production_mix_violation_rate": prod_violation_rate,
                    "shadow_sample_rate": cfg.get("routing", {}).get("shadow_sample_rate", 0.0)},
        "rule_layer": rules,
        "judge_stage_simulated": {"median_latency_ms": judge_latency_ms, "runs": judge_runs,
                                  "avg_input_tokens_per_judged_call": round(avg_in, 1),
                                  "assumed_output_tokens": avg_out},
        "projection": {"peak_factor": peak_factor, **proj},
    }

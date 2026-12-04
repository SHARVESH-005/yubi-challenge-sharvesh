"""Command line entry point: ``python -m voiceguard <command>``.

  generate  write N synthetic calls (+ labels) as JSONL
  audit     audit a JSONL file -> verdicts.jsonl, summary.json, report.html
  eval      score a labelled split (rules-only and rules+judge)
  bench     throughput / latency / cost benchmark
  all       the one-command demo used by `make run` / `docker run`
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from .bench import run_bench
from .evaluate import evaluate, load_labels
from .generator import generate
from .judges import make_judge
from .pipeline import Auditor, load_config, write_jsonl
from .report import render
from .summary import summarise

ROOT = Path(__file__).resolve().parents[2]
# Benchmark size for `all` (the `make run` / docker demo). 5,000 calls keep the whole demo
# well inside the 3-minute budget; `bench --n 100000` gives the headline numbers.
DEFAULT_ALL_BENCH_N = 5_000
DEFAULTS = {"policies": ROOT / "policies" / "default.yaml", "config": ROOT / "config" / "pipeline.yaml",
            "pricing": ROOT / "config" / "pricing.yaml", "labelled": ROOT / "data" / "labelled"}


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _write_text(path: Path, text: str) -> None:
    """UTF-8 with LF line endings on every OS, so outputs are byte-identical across platforms."""
    path.write_text(text, encoding="utf-8", newline="\n")


def _positive_int(text: str) -> int:
    """argparse type: a base-10 integer >= 1 (also applied to string defaults from env vars)."""
    try:
        value = int(str(text).strip())
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value}")
    return value


def _read_lines(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as fh:
        return fh.read().splitlines()


def _policy_meta(auditor: Auditor) -> dict[str, dict[str, str]]:
    return {p.id: {"severity": p.severity, "category": p.category} for p in auditor.policies.policies}


def cmd_generate(a: argparse.Namespace) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "calls.jsonl", "w", encoding="utf-8", newline="\n") as fc, \
            open(out / "labels.jsonl", "w", encoding="utf-8", newline="\n") as fl:
        for call, label in generate(a.n, seed=a.seed):
            fc.write(json.dumps(call, ensure_ascii=False) + "\n")
            fl.write(json.dumps(label, ensure_ascii=False) + "\n")
    _log(f"wrote {a.n} calls to {out}/calls.jsonl (+ labels.jsonl)")


def audit_file(input_path: Path, out: Path, policies: Path, cfg: dict[str, Any], judge,
               workers: int | None, evals=None, bench=None) -> dict[str, Any]:
    auditor = Auditor(policies, cfg, judge, workers=workers)
    lines = _read_lines(input_path)
    out.mkdir(parents=True, exist_ok=True)
    verdicts = list(auditor.run(lines))
    rec = auditor.reconcile()                                # raises if any call is unaccounted for
    write_jsonl(verdicts, out / "verdicts.jsonl")
    summary = summarise(verdicts, _policy_meta(auditor))
    s = auditor.stats
    run = {"input": str(input_path), "policy_version": f"{auditor.policies.version}@{auditor.policies.digest}",
           "judge": f"{judge.provider}:{judge.model}" if judge else "none",
           "wall_s": round(s.wall_s, 3), "calls_per_s": round(s.records / s.wall_s, 1) if s.wall_s else None,
           "routed": s.routed, "judge_calls": s.judge_calls, "judge_errors": s.judge_errors,
           "judge_tokens": {"input": s.input_tokens, "output": s.output_tokens},
           "shadow_sample": {"sampled": s.shadow_sampled, "rule_clean": s.shadow_clean,
                             "judge_found_violation": s.shadow_judge_found}}
    _write_text(out / "summary.json", json.dumps({"run": run, "reconciliation": rec, **summary}, indent=2))
    calls_by_id = {}
    for line in lines:
        try:
            obj = json.loads(line)
            if isinstance(obj, dict) and isinstance(obj.get("call_id"), str):
                calls_by_id.setdefault(obj["call_id"], obj)
        except json.JSONDecodeError:
            pass
    _write_text(out / "report.html", render(summary, rec, run, verdicts, calls_by_id, evals, bench))
    _log(f"audited {rec['records_in']} records in {s.wall_s:.2f}s -> {out}/verdicts.jsonl, summary.json, "
         f"report.html | {rec['by_status']} | ledger reconciled")
    return {"run": run, "reconciliation": rec, "summary": summary}


def cmd_audit(a: argparse.Namespace) -> None:
    cfg = load_config(a.config)
    audit_file(Path(a.input), Path(a.out), Path(a.policies), cfg, make_judge(cfg), a.workers)


def eval_split(calls_path: Path, labels_path: Path, policies: Path, cfg: dict[str, Any],
               judge, workers: int | None = 1) -> dict[str, Any]:
    auditor = Auditor(policies, cfg, judge, workers=workers)
    verdicts = list(auditor.run(_read_lines(calls_path)))
    auditor.reconcile()
    return evaluate(verdicts, load_labels(labels_path), [p.id for p in auditor.policies.policies])


def cmd_eval(a: argparse.Namespace) -> None:
    cfg = load_config(a.config)
    base = DEFAULTS["labelled"]
    calls, labels = (base / f"{a.split}.jsonl", base / f"{a.split}_labels.jsonl") \
        if a.split in ("dev", "holdout") else (Path(a.split), Path(a.labels))
    res = {"rules_only": eval_split(calls, labels, Path(a.policies), cfg, None),
           "rules_plus_judge": eval_split(calls, labels, Path(a.policies), cfg, make_judge(cfg))}
    print(json.dumps(res, indent=2))


def cmd_bench(a: argparse.Namespace) -> None:
    cfg = load_config(a.config)
    res = run_bench(str(a.policies), cfg, str(a.pricing), n=a.n, judge_sample=a.judge_sample)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    _write_text(Path(a.out) / "benchmark.json", json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def cmd_all(a: argparse.Namespace) -> None:
    """generate -> eval (holdout, dev, generated) -> bench -> audit sample -> report."""
    t0 = time.perf_counter()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(a.config)
    pol = Path(a.policies)
    judge = make_judge(cfg)
    jname = f"{judge.provider}:{judge.model}" if judge else "none"

    sample_dir = out / "sample"
    cmd_generate(argparse.Namespace(n=a.n, seed=a.seed, out=sample_dir))

    _log("evaluating labelled splits ...")
    base = DEFAULTS["labelled"]
    evals: dict[str, Any] = {}
    for split in ("holdout", "dev"):
        c, lab = base / f"{split}.jsonl", base / f"{split}_labels.jsonl"
        evals[f"{split} - rules only"] = eval_split(c, lab, pol, cfg, None)
        evals[f"{split} - rules + judge ({jname})"] = eval_split(c, lab, pol, cfg, judge)
    evals["generated sample - rules + judge"] = eval_split(
        sample_dir / "calls.jsonl", sample_dir / "labels.jsonl", pol, cfg, judge, workers=None)
    _write_text(out / "eval.json", json.dumps(evals, indent=2))

    _log(f"benchmarking on {a.bench_n:,} generated calls ...")
    bench = run_bench(str(pol), cfg, str(a.pricing), n=a.bench_n, judge_sample=a.judge_sample)
    _write_text(out / "benchmark.json", json.dumps(bench, indent=2))

    _log("auditing sample ...")
    res = audit_file(sample_dir / "calls.jsonl", out, pol, cfg, judge, None, evals, bench)

    h = evals["holdout - rules only"]
    pj = bench["projection"]["1x"]
    best = max(v["calls_per_s"] for v in bench["rule_layer"].values())
    print("\n=== VoiceGuard run complete =====================================")
    print(f"judge provider        : {jname}")
    print(f"sample audited        : {res['reconciliation']['records_in']:,} records, ledger reconciled, "
          f"{res['summary']['violation_rate']:.1%} violating")
    print(f"holdout (frozen)      : micro P={h['micro']['precision']} R={h['micro']['recall']} "
          f"F1={h['micro']['f1']}; call-level P={h['call_level']['precision']} R={h['call_level']['recall']}")
    print(f"rule-layer throughput : {best:,.0f} calls/s on {bench['environment']['logical_cpus']} CPUs; "
          f"p99 {bench['rule_layer']['workers_1']['per_call']['p99_ms']} ms/call")
    print(f"routed to judge       : {bench['routing']['routed_fraction']:.1%} of calls")
    print(f"100k calls/day        : {pj['rule_layer_cores_at_peak']} cores at {bench['projection']['peak_factor']}x peak; "
          f"judge cost/day {pj['judge_cost_usd_per_day']}")
    print(f"outputs               : {out}/report.html, verdicts.jsonl, summary.json, eval.json, benchmark.json")
    print(f"total time            : {time.perf_counter() - t0:.1f}s")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="voiceguard", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policies", default=str(DEFAULTS["policies"]))
    ap.add_argument("--config", default=str(DEFAULTS["config"]))
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate")
    g.add_argument("--n", type=int, default=2000)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--out", default="data/sample")

    au = sub.add_parser("audit")
    au.add_argument("--input", required=True)
    au.add_argument("--out", default="out")
    au.add_argument("--workers", type=int, default=None)

    ev = sub.add_parser("eval")
    ev.add_argument("--split", default="holdout", help="dev | holdout | path to calls.jsonl")
    ev.add_argument("--labels", help="labels.jsonl when --split is a path")

    b = sub.add_parser("bench")
    b.add_argument("--n", type=_positive_int, default=100_000)
    b.add_argument("--judge-sample", type=_positive_int, default=400)
    b.add_argument("--pricing", default=str(DEFAULTS["pricing"]))
    b.add_argument("--out", default="out")

    al = sub.add_parser("all")
    al.add_argument("--n", type=_positive_int, default=2000, help="sample calls to generate and audit")
    al.add_argument("--seed", type=int, default=7)
    # A string default goes through `type`, so a bad BENCH_N fails with a usage error, not a traceback.
    al.add_argument("--bench-n", type=_positive_int,
                    default=os.environ.get("BENCH_N", "").strip() or str(DEFAULT_ALL_BENCH_N),
                    help=f"benchmark calls (env BENCH_N; default {DEFAULT_ALL_BENCH_N:,})")
    al.add_argument("--judge-sample", type=_positive_int, default=300)
    al.add_argument("--pricing", default=str(DEFAULTS["pricing"]))
    al.add_argument("--out", default="out")
    return ap


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    {"generate": cmd_generate, "audit": cmd_audit, "eval": cmd_eval, "bench": cmd_bench,
     "all": cmd_all}[a.cmd](a)


if __name__ == "__main__":
    main()

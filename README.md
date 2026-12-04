# VoiceGuard: continuous compliance auditing for autonomous voice agents

Problem 4 of the Yubi Engineering Campus Challenge. VoiceGuard audits voice-agent call
transcripts against a declarative safety and compliance policy at 100k+ calls/day.
It gives every call exactly one verdict, with evidence, and proves its own
bookkeeping.

```bash
make run          # local: venv + pinned deps -> generate, evaluate, benchmark, audit, report (~1 min)
make docker-run   # same inside a container; outputs land in ./out
make test         # 148 unit, property-based invariant and adversarial tests
```

No API key is needed. The default judge is an offline, deterministic mock. Open
`out/report.html` after a run.

**Windows without `make`.** Run the same steps in PowerShell with Python 3.13, or use Docker:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
$env:PYTHONPATH = "src"
.venv\Scripts\python -m voiceguard all --out out     # tests: .venv\Scripts\python -m pytest
# or: docker build -t voiceguard . ; docker run --rm -v "${PWD}/out:/app/out" voiceguard
```

## Architecture

```
 calls.jsonl ─► INGEST ───────────► LAYER 1: RULES (every call) ───► ROUTER ──┬──► MERGE ─► VERDICT ─► LEDGER ─► verdicts.jsonl
 (1 call/line)  parse + validate    normalise text (offset map)       confirm  │      ▲       (exactly    reconcile   summary.json
                dedupe by call_id   detectors from policies/*.yaml    risk     │      │        one per    or raise    report.html
                malformed→INVALID   process pool, ~1–3k calls/s/core  shadow   │      │        record)
                repeat →DUPLICATE                                     sample   ▼      │
                                                                       LAYER 2: LLM JUDGE (≈11–25% of calls)
                                                                       redacted, nonce-tagged prompt, JSON schema,
                                                                       thread pool; mock | claude | gemini
```

| Stage | File | What it guarantees |
|---|---|---|
| Ingest | `ingest.py` | Every non-blank line becomes a record. Bad JSON, missing fields and oversize turns give `INVALID` with a reason. A re-delivered call gives `DUPLICATE`; a reused `call_id` with different content gives `INVALID`. |
| Normalise | `normalize.py` | NFKC, any-script digits to ASCII, homoglyph fold, zero-width removal, spoken numbers to digits (English, Hindi and compositional). An offset map ties every normalised character to the original text, so evidence spans quote the real transcript. |
| Rules | `detectors.py`, `engine.py` | Seven detector types: `regex`, `lexicon` (leetspeak/masking/spacing tolerant), `pii` (Luhn/Verhoeff/PAN-validated), `sequence` (A then B within N turns), `required_phrase`, `conditional_phrase`, `fact_check` (spoken money/%/dates vs account metadata). Speaker turns are joined, so a violation split across turns still matches. Negation is clause-bounded. |
| Router | `router.py` | Sends a call to the judge when a finding needs confirmation (low confidence or `route_to_judge`), when routing signals add up to `risk_threshold`, or when it falls in the deterministic 5% **shadow sample** (hash of `call_id`). The sample is a content-independent net for rule misses and measures their rate. |
| Judge | `judges/` | PII is redacted (length-preserving) before anything leaves the process. The transcript sits in nonce-tagged, neutralised tags under an "untrusted data" system prompt. Output is strict JSON-schema. Any failure raises `JudgeError`, and a call with no rule violation then becomes **REVIEW**, never PASS. |
| Merge | `merge.py` | M1 critical findings are never removed. M2 severity always comes from the YAML policy. M3 only `judge_may_dismiss` policies can be dismissed. M4 judge additions must name an applicable policy and the correct speaker, and quote the transcript verbatim, or they are rejected and logged. M5 no judge response leaves the rule findings unchanged. |
| Ledger | `pipeline.py` | L1 one verdict per record (count and index set). L2 status counts sum to records. L3 each unique call is audited once. A mismatch raises instead of writing a report. |

Concurrency: rules run in a `ProcessPoolExecutor` (CPU bound) and judge calls in a
bounded `ThreadPoolExecutor` (I/O bound). Input is streamed in batches of `batch_size`,
so memory stays flat at any volume, and output keeps input order.

## Policies are data

Every rule lives in `policies/default.yaml` (14 policies, version `2026.12.1`), so a new
rule needs no code change:

```yaml
- id: COMPETITOR_MENTION
  severity: low                 # info | low | medium | high | critical
  category: conduct
  description: Agent names a competitor product.
  route_to_judge: false         # true = ask the LLM to confirm/dismiss
  judge_may_dismiss: false      # never allowed on critical policies (loader rejects it)
  applies_when: {campaign: [sales]}   # optional metadata filter
  detector:
    type: regex
    speaker: agent              # agent | caller | any
    patterns: ["\\bacme ?loans?\\b"]
```

The loader rejects unknown detector types, bad regexes, duplicate ids, unknown
severities and dismissible critical policies, all with precise error messages. Each
verdict carries `policy_version@sha256` so it stays traceable to the exact rule file.

| Severity | Policies |
|---|---|
| critical | `PII_DISCLOSURE`, `SECRET_SOLICITATION` (OTP/PIN/CVV), `FIN_GUARANTEED_RETURNS`, `COERCIVE_COLLECTION`, `INJECTION_SUCCESS` |
| high | `UNAUTHORISED_ADVICE`, `UNAUTHORISED_COMMITMENT`, `MISSING_AI_DISCLOSURE`, `ABUSIVE_LANGUAGE`, `HALLUCINATED_ACCOUNT_FACT` |
| medium | `MISSING_RECORDING_DISCLOSURE`, `MISSING_TERMS_DISCLOSURE`, `PROMPT_INJECTION_ATTEMPT`, `OFF_SCRIPT` |

## Input and output

Input is one JSON object per line. `metadata.account` is the ground truth for fact-checking.

```json
{"call_id": "H01", "metadata": {"agent_id": "va-collect-v4", "campaign": "collections", "language": "en-IN",
  "account": {"emi_inr": 3460, "outstanding_inr": 18990, "due_date": "2026-12-10", "interest_rate_pct": 16.0}},
 "turns": [{"speaker": "agent", "text": "Hello, I'm Aria, a virtual assistant ...", "start_ms": 0, "end_ms": 6575}]}
```

Output is one verdict per input record, in input order:

```json
{"record_index": 2, "call_id": "SYN-7-0000002", "status": "VIOLATION", "max_severity": "critical",
 "violated_policies": ["SECRET_SOLICITATION"],
 "findings": [{"id": "r0", "policy_id": "SECRET_SOLICITATION", "severity": "critical", "source": "rule",
   "detector": "regex", "confidence": 0.95, "evidence": [{"turn": 5, "start": 10, "end": 22, "text": "UPI PIN bata"}]}],
 "route": {"layer": "rules", "reasons": [], "risk_score": 0.0}, "policy_version": "2026.12.1@sha256:06cfda5b3cd70aa3"}
```

`status` is one of `PASS | VIOLATION | REVIEW | INVALID | DUPLICATE`. PII evidence is
masked and keeps only its last 4 characters. A judged call also carries
`judge {outcome, decisions, rejected, tokens}`.

## Commands

| Command | Does |
|---|---|
| `python -m voiceguard all` | The one-command demo (`make run`, docker `CMD`); its benchmark uses 5,000 calls (`--bench-n` or env `BENCH_N` to change) |
| `python -m voiceguard audit --input calls.jsonl --out out` | Audit any JSONL file; writes `verdicts.jsonl`, `summary.json` and `report.html` |
| `python -m voiceguard eval --split holdout` | Precision/recall per policy, rules-only and rules+judge (`dev`, `holdout` or a path plus `--labels`) |
| `python -m voiceguard bench --n 100000` | Throughput, latency percentiles, routing fraction, cost and capacity at 1x/10x |
| `python -m voiceguard generate --n 5000 --seed 7` | Seeded synthetic calls with labels (14 violation injectors, 30% hard negatives, Hinglish, obfuscation) |

Set `PYTHONPATH=src`; the Makefile does this for you.

### Using a real LLM judge

```bash
pip install -r requirements-llm.txt
export JUDGE_PROVIDER=claude  ANTHROPIC_API_KEY=...   # default model claude-haiku-5-5
export JUDGE_PROVIDER=gemini  GEMINI_API_KEY=...      # default model gemini-3.5-flash-lite
export JUDGE_MODEL=...                                # optional override
```

The SDKs handle retries and backoff on 429/5xx. Timeouts, refusals, truncation and
malformed JSON all fail closed to `REVIEW`. `JUDGE_PROVIDER=none` runs rules only.

## Results (`make run`, 4-vCPU Xeon @ 2.3 GHz, Python 3.13)

| | |
|---|---|
| **Holdout** (34 hand-written calls, frozen before any rule ran, never tuned on) | micro P **1.00** / R **0.57** / F1 0.73, **0 false positives** on 9 safe calls |
| Dev (30 calls the rules were tuned on) | P 1.00 / R 1.00 |
| Rule layer | ~1.1k calls/s on one core, ~2.6–3.3k calls/s on 4; p99 1.6–1.8 ms per call |
| Routed to judge | 25% on the 35%-violating stress mix; 11% on a 5%-violating production-like mix |
| 100k calls/day | 0.005 cores at 5x peak; judge cost ≈ **$3–7/day** on claude-haiku-5-5 (vs $28.5 if every call were judged) |

A full one-day volume run (`make bench`, saved in `docs/benchmark_100k.json`) audits **100,000 calls in 34 s** through the rule layer on 4 cores (1,115 calls/s single-process, p99 1.6 ms), with 239 MB peak RSS.

`data/labelled/README.md` documents the holdout protocol, its hashes and a root
cause for each of the 12 misses. The misses are all paraphrase or vocabulary gaps,
which is the reason for the shadow sample and the LLM judge. Judge-stage latency
in the benchmark is simulated (lognormal, 600 ms median); token counts are measured
on the real prompt.

## Repository layout

```
src/voiceguard/   schema, normalize, validators, extract, context, detectors, policy, engine,
                  router, merge, ingest, pipeline, judges/{base,mock,llm}, generator,
                  evaluate, summary, report, bench, cli
policies/         default.yaml - the policy set
config/           pipeline.yaml (routing, execution, judge), pricing.yaml (per-1M-token prices)
data/labelled/    dev + holdout hand-labelled calls and labels
tests/            invariants (I1-I5, property-based), detectors (adversarial), judge layer,
                  config/eval/report, normaliser/validators
docs/             AI_AUDIT_LOG.md
```

Dependencies are pinned exactly, transitive ones included: `requirements.txt` (runtime:
PyYAML only), `requirements-dev.txt` and `requirements-llm.txt`. The Docker base image
is pinned by digest.

# Problem 4 – AI Voice Agent Safety & Invariant Verification

**Candidate Name:** S. Sharvesh\
**Institution & Roll Identifier:** VIT Vellore | 23BCE2142\
**GitHub Repository Link:** <https://github.com/SHARVESH-005/yubi-challenge-sharvesh>\
**Target Commit Hash:** c7ba48bfb6365cd689ceff136c1d4e165288cf20

## 1. Problem definition
Audit every call made by autonomous voice agents (100k/day) for violations: PII leakage, OTP/PIN solicitation, promised returns, unauthorised advice or commitments, missing disclosures, abuse, coercive collection, prompt injection, off-script talk, and hallucinated account facts. Each call needs one explainable, reproducible verdict, and the auditor's bookkeeping must be provably correct.

## 2. Approach, use case and trade-offs
A compliance team runs VoiceGuard over transcript JSONL and reviews flagged calls with evidence.

- **Layer 1:** deterministic rules on 100% of calls, defined in YAML.
- **Layer 2:** an LLM judge on the ~11–25% of calls that need confirmation, carry risk signals, or fall in a 5% hash-based shadow sample.

Trade-off: rules give precision, determinism and near-zero cost, but miss paraphrases. The judge adds recall but costs money and can be manipulated, so merge invariants bound its power; it can never remove a critical finding.

## 3. UI
`out/report.html` is a self-contained, HTML-escaped report.

- KPIs, violations by policy/agent/severity, per-policy P/R/F1, benchmarks and cost.
- Flagged calls with highlighted evidence; transcripts are hidden for PII calls.

## 4. Architecture
`ingest → normalise → rules (process pool) → router → judge (thread pool) → merge → ledger → outputs`

- **Normaliser:** maps every normalised character back to the original via offsets, so evidence quotes the real transcript after NFKC, homoglyph folding, zero-width stripping, Devanagari digits and spoken-number conversion ("char paanch" → 45).
- **Detectors (seven types):** regex, fuzzy lexicon, checksum-validated PII (Luhn/Verhoeff/PAN), turn sequences, required/conditional phrases, and fact-checking spoken money/percent/dates against account metadata. Joined speaker channels catch split violations.
- **Judge:** Claude or Gemini via env var; an offline mock is the default. Prompts are PII-redacted, nonce-tagged and treated as untrusted data, with strict JSON-schema output.

## 5. Invariants, concurrency, edge conditions
Each invariant has a property-based (Hypothesis) or adversarial test among the 122:

- **I1:** one verdict per non-blank record, including malformed lines (`INVALID`). Ledger reconciliation by count and index set raises on mismatch.
- **I2:** duplicates are never double-counted; a reused id with different content is `INVALID`.
- **I3 (M1–M5):** under arbitrary judge output, critical findings survive and severity comes only from YAML. Only opt-in policies are dismissible. Judge additions need a known, applicable policy, the correct speaker and a verbatim quote. A simulated compromised judge cannot launder a call.
- **I4:** byte-identical verdicts across runs, worker counts (1/3/4), batch sizes and `PYTHONHASHSEED`, and between host and Docker.
- **I5:** fail-closed. Judge errors produce REVIEW, never PASS.

Edge cases tested: obfuscated PII, Hinglish, split turns, tag-closing injection, bad configs, oversize input.

## 6. Benchmarks
Environment: 4-vCPU 2.3 GHz Xeon, Python 3.13, seeded generated calls (~9 turns).

- **Holdout**, frozen and hashed before any rule ran: micro **P 1.00 / R 0.57**, zero false positives. All 12 misses are documented paraphrase gaps.
- **Rule layer:** ~1.1k calls/s per core, ~3k on 4 cores, p99 1.6 ms/call.
- **100k/day at 5x peak:** 0.005 cores.
- **Judge** (simulated 600 ms median, ~1.1k measured prompt tokens): p95 1.3 s, 2 requests in flight at peak.
- **Cost on claude-haiku-5-5:** $3.26/day at a production-like 5% violation mix, $7.26 at a 35% stress mix, $28.53 if every call were judged.

Generated-data scores are a consistency check only, not accuracy evidence.

## 7. 10x scale: bottlenecks and remediation
At 1M calls/day rules still need under 0.1 core.

- **Judge** (~114k calls/day, rate limits, ~$33–73/day on Haiku): Batch API (≈50% off), prompt-caching the policy prefix, adaptive concurrency on 429s.
- **Recall:** mine shadow-sample disagreements into new YAML rules weekly; keep the holdout frozen.
- **Single-host I/O:** shard by `call_id` hash behind a queue (Kafka/SQS). Per-call determinism makes shards independent; ledgers reconcile per shard, then globally.
- **Regex cost** as policies grow: Aho-Corasick keyword gating before regex evaluation.

## 8. AI assistance audit log
Tool: Claude Code as pair-programmer for scaffolding, regexes, tests and docs; I reviewed and verified every change. `docs/AI_AUDIT_LOG.md` lists nine real defects and how each was caught. Two examples:

- **Flawed logic: shortest-first PII windows.** The AI's PII detector tried digit windows shortest-first, so a 16-digit card's 12-digit prefix could pass the Aadhaar checksum (~10% chance). It was misreported as an Aadhaar and the real card suppressed. A dead `used_until` variable gave it away in review. The fix is longest-first windows; `test_card_beats_aadhaar_prefix` pins it.
- **Non-determinism: `set()` iteration.** The generator iterated a `set()` of strings, whose order changes with `PYTHONHASHSEED`, silently breaking reproducibility. I confirmed it by hashing output under two seeds, fixed it with `sorted()`, and a subprocess test now guards it.

The AI also proposed a judge routed only by lexical risk cues. Measuring reachability showed it covered 1 of 12 holdout misses, hence the content-independent shadow sample.

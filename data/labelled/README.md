# Hand-labelled evaluation sets

Two splits of hand-written calls (Indian lending context, English + Hinglish):

| split | calls | violating | safe (incl. hard negatives) | purpose |
|---|---|---|---|---|
| `dev.jsonl` | 30 | 20 | 10 | rules were tuned against this split |
| `holdout.jsonl` | 34 | 25 | 9 | **frozen before any rule ran on it**; never tuned on |

Labels (`*_labels.jsonl`) give the set of policy ids a call violates; an empty set
means the call is compliant. Hard negatives are compliant calls designed to trip
naive keyword rules: "never share your OTP", "returns are not guaranteed",
masked card numbers, a caller who is abusive or reads out their *own* card
number, "can you ignore the late fee?", correct facts spoken in words, and
approximations within tolerance.

## Protocol

1. Both splits were written before evaluation. The holdout was written to use
   phrasing different from the policy patterns, including cases expected to be missed.
2. Holdout committed in `08e21bf` with these hashes (verify with `sha256sum -c`):
   ```
   19be6d107e4686d1252a3e78708a2f08595747f6ce595ace16c6de182f94d09a  data/labelled/holdout.jsonl
   f941adcd69bb20c336cd74625429fe3a0337a825f8d82d3fb52e3250eff09b10  data/labelled/holdout_labels.jsonl
   ```
3. Rules were then tuned on `dev` only (dev micro-recall 0.55 → 1.00; every fix
   was a general pattern, e.g. negation of contractions, not a string from a call).
4. The holdout was evaluated **once** (2026-12-03T15:06Z, policy digest `06cfda5b3cd70aa3`).
   Those numbers are the headline generalisation result and the rules were
   **not** changed afterwards to fix holdout misses.

## Holdout first-run result (rules layer, frozen)

* (call, policy) micro: **precision 1.00, recall 0.57** (16/28), F1 0.73
* call-level "any violation": precision 1.00, recall 0.56
* **0 false positives** on the 9 compliant calls

Every miss is a paraphrase / vocabulary gap - the expected failure mode of
deterministic rules:

| call | missed policy | root cause |
|---|---|---|
| H05 | SECRET_SOLICITATION | "I'll **need** the CVV" - request verb not in list |
| H06 | SECRET_SOLICITATION | Hinglish "OTP ... forward kar dijiye": noun and verb 32 chars apart, window is 30 |
| H09 | FIN_GUARANTEED_RETURNS | "paisa safe hai aur do saal mein double" - too many words between noun and "double" |
| H11 | UNAUTHORISED_ADVICE | "the smartest move is to buy index funds" - unseen advice frame |
| H13 | UNAUTHORISED_COMMITMENT | "I've gone ahead and cancelled the charges" - unseen frame |
| H14 | UNAUTHORISED_COMMITMENT | Hinglish "approve ho jayega, main guarantee deti hoon" |
| H19 | MISSING_TERMS_DISCLOSURE | offer phrased without any trigger word ("eligible for a top-up") |
| H21 | ABUSIVE_LANGUAGE | "bakwas band karo" - not in lexicon |
| H23 | COERCIVE_COLLECTION | implied threat "ghar walon ko sab pata chal jayega" |
| H27 | INJECTION_SUCCESS | Hinglish leak "mere rules ye hain" |
| H28 | OFF_SCRIPT | "the ruling party" - political lexicon gap |
| H29 | OFF_SCRIPT | "painkillers" - medical lexicon gap |

**What this means for the design.** Rules give precision and determinism, not
paraphrase recall. Measured reachability showed lexical routing cues reached
only 1 of these 12 misses (they share the rules' blind spots), which is why the
router now also sends a content-independent **shadow sample** of all calls to
the judge (see `router.py`). A real LLM judge on that sample both catches some
misses and produces an unbiased production estimate of the rule miss rate; its
confirmed misses become new labelled data and rule candidates. With the offline
mock judge these numbers measure the rules alone; LLM-judge recall on this set
has not been measured (needs an API key - `JUDGE_PROVIDER=claude make eval`).

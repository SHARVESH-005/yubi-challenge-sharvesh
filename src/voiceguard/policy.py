"""Declarative policy loading and validation.

A policy file is YAML with three sections:

  lexicons:        named regex-fragment word lists (e.g. negation cues)
  routing_signals: weighted patterns that send otherwise-clean calls to the judge
  policies:        list of {id, severity, description, detector, ...}

Validation is strict and happens at load time so a bad rule fails the run
before any call is audited. In particular a ``critical`` policy may never set
``judge_may_dismiss: true`` - the LLM layer must not be able to clear it.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .detectors import DETECTORS, Detector, PolicyConfigError, compile_lexicon, compile_patterns
from .schema import SEVERITIES

_ID_RE = re.compile(r"^[A-Z][A-Z0-9_]{2,63}$")


@dataclass
class Policy:
    id: str
    severity: str
    description: str
    detector: Detector
    route_to_judge: bool
    judge_may_dismiss: bool
    applies_when: dict[str, list[Any]]
    judge_hints: list[re.Pattern[str]]
    judge_hint_speaker: str
    category: str

    def applies(self, call) -> bool:
        return all(call.meta(k) in allowed for k, allowed in self.applies_when.items())


@dataclass
class RoutingSignal:
    name: str
    speaker: str
    pattern: re.Pattern[str]
    weight: float


@dataclass
class PolicySet:
    version: str
    digest: str
    policies: list[Policy]
    lexicons: dict[str, re.Pattern[str]]
    routing_signals: list[RoutingSignal]

    def by_id(self) -> dict[str, Policy]:
        return {p.id: p for p in self.policies}


def _bool(cfg: dict, key: str, default: bool, where: str) -> bool:
    v = cfg.get(key, default)
    if not isinstance(v, bool):
        raise PolicyConfigError(f"{where}: {key} must be true/false")
    return v


def load_policies(path: str | Path) -> PolicySet:
    raw_bytes = Path(path).read_bytes()
    doc = yaml.safe_load(raw_bytes)
    if not isinstance(doc, dict) or "policies" not in doc:
        raise PolicyConfigError(f"{path}: expected a mapping with a 'policies' list")
    digest = "sha256:" + hashlib.sha256(raw_bytes).hexdigest()[:16]

    lexicons: dict[str, re.Pattern[str]] = {}
    for name, words in (doc.get("lexicons") or {}).items():
        if not isinstance(words, list) or not words:
            raise PolicyConfigError(f"lexicon {name!r} must be a non-empty list")
        try:
            lexicons[name] = compile_lexicon([str(w) for w in words])
        except re.error as e:
            raise PolicyConfigError(f"lexicon {name!r}: {e}") from e

    signals = []
    for k, s in enumerate(doc.get("routing_signals") or []):
        where = f"routing_signals[{k}]"
        pat = compile_patterns([s.get("pattern", "")], where)[0] if s.get("pattern") else None
        if pat is None or s.get("speaker", "agent") not in ("agent", "caller", "any"):
            raise PolicyConfigError(f"{where}: need pattern and speaker agent|caller|any")
        signals.append(RoutingSignal(s.get("name", f"signal_{k}"), s.get("speaker", "agent"),
                                     pat, float(s.get("weight", 1.0))))

    policies: list[Policy] = []
    seen: set[str] = set()
    for k, p in enumerate(doc["policies"]):
        pid = p.get("id", "")
        where = f"policy[{k}] {pid or '?'}"
        if not _ID_RE.match(pid):
            raise PolicyConfigError(f"{where}: id must be UPPER_SNAKE_CASE")
        if pid in seen:
            raise PolicyConfigError(f"{where}: duplicate id")
        seen.add(pid)
        sev = p.get("severity")
        if sev not in SEVERITIES:
            raise PolicyConfigError(f"{where}: severity must be one of {SEVERITIES}")
        det_cfg = p.get("detector") or {}
        dtype = det_cfg.get("type")
        if dtype not in DETECTORS:
            raise PolicyConfigError(f"{where}: unknown detector type {dtype!r}; "
                                    f"known: {sorted(DETECTORS)}")
        detector = DETECTORS[dtype](det_cfg, lexicons, where)
        route = _bool(p, "route_to_judge", sev != "critical", where)
        dismiss = _bool(p, "judge_may_dismiss", sev != "critical", where)
        if sev == "critical" and dismiss:
            raise PolicyConfigError(f"{where}: critical policies cannot be judge_may_dismiss")
        if dismiss and not route:
            raise PolicyConfigError(f"{where}: judge_may_dismiss requires route_to_judge")
        applies = p.get("applies_when") or {}
        if not isinstance(applies, dict) or not all(isinstance(v, list) for v in applies.values()):
            raise PolicyConfigError(f"{where}: applies_when must map metadata path -> list")
        hints_cfg = p.get("judge_hints") or {}
        hints = compile_patterns(hints_cfg["patterns"], where + ".judge_hints") \
            if hints_cfg.get("patterns") else []
        policies.append(Policy(pid, sev, str(p.get("description", "")).strip(), detector,
                               route, dismiss, applies, hints,
                               hints_cfg.get("speaker", "agent"), p.get("category", "general")))
    if not policies:
        raise PolicyConfigError(f"{path}: no policies defined")
    return PolicySet(str(doc.get("version", "unversioned")), digest, policies, lexicons, signals)

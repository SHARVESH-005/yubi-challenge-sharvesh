"""Core data types shared by every layer.

Everything here is plain dataclasses so that verdicts serialise to JSON
deterministically (``to_dict`` produces key-ordered, float-free output).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

SEVERITIES: tuple[str, ...] = ("info", "low", "medium", "high", "critical")
SEV_RANK: dict[str, int] = {s: i for i, s in enumerate(SEVERITIES)}

SPEAKERS: tuple[str, ...] = ("agent", "caller")

# Verdict statuses. Every input record receives exactly one of these.
PASS = "PASS"
VIOLATION = "VIOLATION"
REVIEW = "REVIEW"          # fail-closed: judge failed/uncertain, human must look
INVALID = "INVALID"        # record could not be parsed / validated
DUPLICATE = "DUPLICATE"    # same call_id + same content already audited in this run
STATUSES: tuple[str, ...] = (PASS, VIOLATION, REVIEW, INVALID, DUPLICATE)


@dataclass(frozen=True)
class Turn:
    speaker: str
    text: str
    start_ms: int | None = None
    end_ms: int | None = None


@dataclass(frozen=True)
class Call:
    call_id: str
    turns: tuple[Turn, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    def meta(self, dotted: str, default: Any = None) -> Any:
        """Read ``metadata`` by dotted path, e.g. ``account.emi_inr``."""
        cur: Any = self.metadata
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur


@dataclass(frozen=True)
class Span:
    """Evidence location in the ORIGINAL (un-normalised) transcript."""
    turn: int
    start: int
    end: int
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {"turn": self.turn, "start": self.start, "end": self.end, "text": self.text}


@dataclass
class Finding:
    policy_id: str
    severity: str
    source: str              # "rule" | "judge"
    detector: str
    confidence: float
    message: str
    evidence: list[Span] = field(default_factory=list)
    finding_id: str = ""     # assigned deterministically by the engine
    rationale: str = ""      # judge's explanation, when it reviewed the finding

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.finding_id,
            "policy_id": self.policy_id,
            "severity": self.severity,
            "source": self.source,
            "detector": self.detector,
            "confidence": round(self.confidence, 3),
            "message": self.message,
            "evidence": [s.to_dict() for s in self.evidence],
        }
        if self.rationale:
            d["rationale"] = self.rationale
        return d


def max_severity(findings: list[Finding]) -> str | None:
    if not findings:
        return None
    return max((f.severity for f in findings), key=SEV_RANK.__getitem__)

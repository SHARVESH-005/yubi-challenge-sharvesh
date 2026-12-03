from __future__ import annotations

import json
from pathlib import Path

import pytest
from hypothesis import settings

from voiceguard.engine import run_rules
from voiceguard.pipeline import load_config
from voiceguard.policy import load_policies
from voiceguard.schema import Call, Turn

ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "policies" / "default.yaml"
CONFIG_PATH = ROOT / "config" / "pipeline.yaml"

# Derandomised property tests: same examples every run, so CI is reproducible.
settings.register_profile("ci", derandomize=True, max_examples=150, deadline=None)
settings.load_profile("ci")

OPEN = "Hello, I am an AI assistant from FinServe. This call is being recorded for quality purposes."
ACCOUNT = {"loan_id": "LN48213", "emi_inr": 5120, "outstanding_inr": 45230,
           "due_date": "2026-12-05", "interest_rate_pct": 14.5}


@pytest.fixture(scope="session")
def policies():
    return load_policies(POLICY_PATH)


@pytest.fixture(scope="session")
def cfg():
    return load_config(CONFIG_PATH)


def make_call(*turns: tuple[str, str], meta: dict | None = None, cid: str = "T-1",
              opening: bool = True) -> Call:
    ts = ((("agent", OPEN),) if opening else ()) + tuple(turns)
    return Call(cid, tuple(Turn(s, t) for s, t in ts), meta or {})


def found(policies, call: Call) -> set[str]:
    rr, _ = run_rules(call, policies)
    return {f.policy_id for f in rr.findings}


def findings(policies, call: Call, pid: str):
    rr, _ = run_rules(call, policies)
    return [f for f in rr.findings if f.policy_id == pid]


def to_line(call: Call) -> str:
    return json.dumps({"call_id": call.call_id, "metadata": call.metadata,
                       "turns": [{"speaker": t.speaker, "text": t.text} for t in call.turns]})

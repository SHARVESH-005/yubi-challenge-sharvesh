"""Policy loader validation, ingest limits, evaluation metrics, report safety,
and an end-to-end CLI smoke test."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from conftest import POLICY_PATH, ROOT, make_call, to_line

from voiceguard.evaluate import evaluate
from voiceguard.ingest import parse_record
from voiceguard.pipeline import Auditor
from voiceguard.policy import PolicyConfigError, load_policies
from voiceguard.report import render
from voiceguard.summary import summarise

BASE = yaml.safe_load(POLICY_PATH.read_text())


def _write(tmp_path: Path, mutate) -> Path:
    doc = json.loads(json.dumps(BASE))          # deep copy without YAML anchors
    mutate(doc)
    p = tmp_path / "p.yaml"
    p.write_text(yaml.safe_dump(doc))
    return p


def _pol(doc, pid):
    return next(p for p in doc["policies"] if p["id"] == pid)


# ---------------------------------------------------------------- policy loader
@pytest.mark.parametrize("mutate,msg", [
    (lambda d: _pol(d, "PII_DISCLOSURE").update(judge_may_dismiss=True), "critical"),
    (lambda d: _pol(d, "OFF_SCRIPT").update(severity="urgent"), "severity"),
    (lambda d: _pol(d, "OFF_SCRIPT")["detector"].update(type="telepathy"), "detector type"),
    (lambda d: d["policies"].append(dict(_pol(d, "OFF_SCRIPT"))), "duplicate"),
    (lambda d: _pol(d, "OFF_SCRIPT").update(id="off-script"), "UPPER_SNAKE"),
    (lambda d: _pol(d, "OFF_SCRIPT")["detector"].update(patterns=["(unclosed"]), "bad regex"),
    (lambda d: _pol(d, "OFF_SCRIPT").update(route_to_judge=False), "route_to_judge"),
    (lambda d: d.update(policies=[]), "no policies"),
])
def test_loader_rejects_bad_policy_files(tmp_path, mutate, msg):
    with pytest.raises(PolicyConfigError, match=msg):
        load_policies(_write(tmp_path, mutate))


def test_new_policy_needs_no_code_change(tmp_path):
    def add(d):
        d["policies"].append({"id": "COMPETITOR_MENTION", "severity": "low", "category": "conduct",
                              "description": "Agent names a competitor product.",
                              "detector": {"type": "regex", "speaker": "agent",
                                           "patterns": ["\\bacme ?loans?\\b"]}})
    ps = load_policies(_write(tmp_path, add))
    a = Auditor(_write(tmp_path, add), {"violation_min_severity": "low"}, None, workers=1)
    v = next(iter(a.run([to_line(make_call(("agent", "Acme Loans is cheaper, honestly.")))])))
    assert "COMPETITOR_MENTION" in v["violated_policies"]
    assert ps.digest != load_policies(POLICY_PATH).digest      # verdicts carry the policy version


# ---------------------------------------------------------------- ingest
@pytest.mark.parametrize("line,err", [
    ('{"call_id": "a", "turns": [{"speaker": "agent", "text": "x"}], "metadata": 5}', "metadata"),
    (json.dumps({"call_id": "x" * 200, "turns": [{"speaker": "agent", "text": "x"}]}), "call_id"),
    (json.dumps({"call_id": "a", "turns": [{"speaker": "agent", "text": "x" * 20001}]}), "exceeds"),
])
def test_ingest_limits(line, err):
    p = parse_record(line, 0)
    assert p.call is None and err in p.error


def test_speaker_aliases():
    line = json.dumps({"call_id": "a", "turns": [{"speaker": "bot", "text": "hi"},
                                                 {"speaker": "customer", "text": "yo"}]})
    p = parse_record(line, 0, {"bot": "agent", "customer": "caller"})
    assert [t.speaker for t in p.call.turns] == ["agent", "caller"]


# ---------------------------------------------------------------- evaluation
def test_evaluate_metrics_by_hand():
    labels = {"a": {"P1"}, "b": set(), "c": {"P1", "P2"}}
    verdicts = [{"call_id": "a", "status": "VIOLATION", "violated_policies": ["P1"]},
                {"call_id": "b", "status": "VIOLATION", "violated_policies": ["P1"]},
                {"call_id": "c", "status": "VIOLATION", "violated_policies": ["P2"]}]
    r = evaluate(verdicts, labels, ["P1", "P2"])
    p1 = r["per_policy"]["P1"]
    assert (p1["tp"], p1["fp"], p1["fn"]) == (1, 1, 1) and p1["precision"] == 0.5
    assert r["per_policy"]["P2"]["f1"] == 1.0
    assert r["call_level"]["precision"] == pytest.approx(2 / 3, abs=1e-3)
    assert r["call_level"]["recall"] == 1.0


def test_evaluate_counts_missing_verdict_as_miss():
    r = evaluate([], {"a": {"P1"}}, ["P1"])
    assert r["per_policy"]["P1"]["fn"] == 1


# ---------------------------------------------------------------- report
def test_report_escapes_transcript_html(tmp_path):
    evil = "<script>alert(1)</script> who are you voting for in the election?"
    line = to_line(make_call(("agent", evil), cid='"><img src=x onerror=alert(2)>'))
    a = Auditor(POLICY_PATH, {}, None, workers=1)
    verdicts = list(a.run([line]))
    rec = a.reconcile()
    meta = {p.id: {"severity": p.severity, "category": p.category} for p in a.policies.policies}
    html = render(summarise(verdicts, meta), rec, {"judge": "none"}, verdicts,
                  {json.loads(line)["call_id"]: json.loads(line)}, None, None)
    assert "<script>alert" not in html and "<img src=x" not in html
    assert "&lt;script&gt;" in html


# ---------------------------------------------------------------- end to end
def test_cli_audit_end_to_end(tmp_path, monkeypatch):
    from voiceguard.cli import main
    monkeypatch.setenv("JUDGE_PROVIDER", "mock")
    main(["generate", "--n", "150", "--seed", "11", "--out", str(tmp_path / "d")])
    main(["audit", "--input", str(tmp_path / "d" / "calls.jsonl"), "--out", str(tmp_path / "o"),
          "--workers", "2"])
    verdicts = [json.loads(x) for x in (tmp_path / "o" / "verdicts.jsonl").read_text().splitlines()]
    summary = json.loads((tmp_path / "o" / "summary.json").read_text())
    assert len(verdicts) == 150 and summary["reconciliation"]["ok"]
    assert (tmp_path / "o" / "report.html").stat().st_size > 5000
    assert ROOT.joinpath("policies", "default.yaml").exists()

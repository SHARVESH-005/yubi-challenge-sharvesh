"""Self-contained HTML dashboard (no JS libraries, no network).

All transcript-derived text is HTML-escaped: transcripts are untrusted input
and the report must not become an XSS vector for whoever opens it.
"""
from __future__ import annotations

import html
from typing import Any

from .judges.base import redact_for_judge
from .schema import SEV_RANK

E = html.escape

CSS = """
.viz-root{color-scheme:light;--surface-1:#fff;--surface-2:#f6f6f6;--border:#e2e2e2;
 --text-primary:#191919;--text-secondary:#666;--series-1:#257de0;--grid:#ececec;
 --critical:#dc3c3d;--serious:#f18a59;--warning:#fbb315;--good:#0aac23}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme=light])) .viz-root{color-scheme:dark;
 --surface-1:#191919;--surface-2:#222;--border:#333;--text-primary:#efefef;--text-secondary:#9c9c9c;
 --series-1:#338ced;--grid:#2a2a2a}}
body{margin:0;font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
.viz-root{background:var(--surface-1);color:var(--text-primary);padding:28px 32px;max-width:1200px;margin:auto}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:32px 0 10px}
.muted{color:var(--text-secondary)}.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-top:18px}
.tile{background:var(--surface-2);border:1px solid var(--border);border-radius:8px;padding:12px 14px}
.tile .v{font-size:26px;font-weight:600;font-variant-numeric:tabular-nums}.tile .l{color:var(--text-secondary);font-size:12px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:24px}@media(max-width:900px){.grid2{grid-template-columns:1fr}}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--border);vertical-align:top}
th{color:var(--text-secondary);font-weight:500}td.n{text-align:right;font-variant-numeric:tabular-nums}
.badge{display:inline-block;padding:1px 7px;border-radius:10px;font-size:11px;font-weight:600;border:1px solid currentColor}
.sev-critical{color:var(--critical)}.sev-high{color:var(--serious)}.sev-medium{color:var(--text-secondary)}
.ok{color:var(--good)}mark{background:rgba(37,125,224,.18);color:inherit;border-radius:3px;padding:0 2px}
svg text{fill:var(--text-primary);font-size:12px}svg .axis{fill:var(--text-secondary)}
.bar{fill:var(--series-1)}.bar:hover{opacity:.8}details{margin-top:6px}details>summary{cursor:pointer;padding:6px 0}code{font-size:12px}
"""


def _sev(sev: str | None) -> str:
    return f'<span class="badge sev-{E(sev or "none")}">{E(sev or "-")}</span>' if sev else "-"


def hbar(rows: list[tuple[str, float, str]], fmt=lambda v: f"{v:g}", width: int = 560) -> str:
    """Horizontal bars, one series. rows = (label, value, tooltip)."""
    if not rows:
        return '<p class="muted">No data.</p>'
    label_w, bar_h, gap = 250, 18, 8
    vmax = max(v for _, v, _ in rows) or 1
    plot_w = width - label_w - 60
    h = len(rows) * (bar_h + gap)
    out = [f'<svg role="img" width="100%" viewBox="0 0 {width} {h}" preserveAspectRatio="xMinYMin meet">']
    for i, (lab, v, tip) in enumerate(rows):
        y = i * (bar_h + gap)
        w = max(2.0, plot_w * v / vmax) if v else 0
        out.append(f'<text x="{label_w - 8}" y="{y + 13}" text-anchor="end">{E(lab)}</text>')
        if w:
            out.append(f'<rect class="bar" x="{label_w}" y="{y}" width="{w:.1f}" height="{bar_h}" rx="4">'
                       f'<title>{E(tip)}</title></rect>')
        out.append(f'<text x="{label_w + w + 6:.1f}" y="{y + 13}">{E(fmt(v))}</text>')
    out.append("</svg>")
    return "".join(out)


def _highlight(text: str, spans: list[tuple[int, int]]) -> str:
    out, pos = [], 0
    for a, b in sorted(spans):
        if a < pos:
            continue
        out.append(E(text[pos:a]))
        out.append(f"<mark>{E(text[a:b])}</mark>")
        pos = b
    out.append(E(text[pos:]))
    return "".join(out)


def _eval_table(name: str, ev: dict[str, Any], open_: bool = True) -> str:
    rows = []
    for pid, m in ev["per_policy"].items():
        if m["support"] == 0 and m["fp"] == 0:
            continue
        f = lambda x: "-" if x is None else f"{x:.2f}"  # noqa: E731
        rows.append(f"<tr><td><code>{E(pid)}</code></td><td class=n>{m['support']}</td>"
                    f"<td class=n>{f(m['precision'])}</td><td class=n>{f(m['recall'])}</td>"
                    f"<td class=n>{f(m['f1'])}</td><td class=n>{m['fp']}</td><td class=n>{m['fn']}</td></tr>")
    mi, cl = ev["micro"], ev["call_level"]
    head = (f"<b>{E(name)}</b> <span class=muted>&middot; {ev['calls']} calls ({ev['violating_calls']} violating) "
            f"&middot; micro P {mi['precision']} / R {mi['recall']} / F1 {mi['f1']} &middot; call-level "
            f"P {cl['precision']} / R {cl['recall']} &middot; macro-F1 {ev['macro_f1']}</span>")
    return (f"<details{' open' if open_ else ''}><summary>{head}</summary>"
            "<table><tr><th>policy</th><th class=n>support</th><th class=n>precision</th><th class=n>recall</th>"
            "<th class=n>F1</th><th class=n>FP</th><th class=n>FN</th></tr>" + "".join(rows) + "</table></details>")


def _projection_note(bench: dict[str, Any]) -> str:
    """Cost depends on traffic mix; the benchmark corpus is deliberately violation-heavy."""
    rt, p1 = bench["routing"], bench["projection"]["1x"]
    if "judge_cost_usd_per_day_production_mix" not in p1:
        return ""
    cheap = min(p1["judge_cost_usd_per_day_production_mix"].items(), key=lambda kv: kv[1])
    return ("<p class=muted>" + E(
        f"Projection uses the stress mix ({rt['stress_mix_violation_rate']:.0%} violating, "
        f"{rt['routed_fraction']:.1%} routed). On a production-like mix "
        f"({rt['production_mix_violation_rate']:.0%} violating) {rt['routed_fraction_production_mix']:.1%} "
        f"of calls are routed ({p1['judged_calls_per_day_production_mix']:,}/day at 100k), costing "
        f"${cheap[1]:,.2f}/day on {cheap[0]}. Judging every call would cost "
        f"${p1['judge_cost_usd_per_day_if_all_calls_judged'][cheap[0]]:,.2f}/day on the same model. "
        f"Judge latency is simulated ({bench['judge_stage_simulated']['median_latency_ms']:.0f} ms median); "
        "token counts are measured on the real prompt.") + "</p>")


def render(summary: dict[str, Any], reconciliation: dict[str, Any], run: dict[str, Any],
           verdicts: list[dict[str, Any]], calls_by_id: dict[str, dict[str, Any]],
           evals: dict[str, dict[str, Any]] | None = None, bench: dict[str, Any] | None = None,
           max_rows: int = 150) -> str:
    st = summary["by_status"]
    audited = summary["unique_calls_audited"] or 1
    judged = summary["by_layer"].get("judge", 0)
    crit = summary["calls_by_max_severity"].get("critical", 0)
    tiles = [
        (f"{summary['records']:,}", "records in"),
        (f"{audited:,}", "unique calls audited"),
        (f"{summary['violation_rate']:.1%}", "calls with a violation"),
        (f"{crit:,}", "calls with a critical violation"),
        (f"{st.get('REVIEW', 0):,}", "sent to human review"),
        (f"{judged / audited:.1%}", "calls routed to LLM judge"),
    ]
    rec_ok = reconciliation.get("ok")
    parts = [f"<!DOCTYPE html><html lang=en><head><meta charset=utf-8><title>VoiceGuard audit report</title>"
             f"<meta name=viewport content='width=device-width,initial-scale=1'><style>{CSS}</style></head>"
             f"<body><div class=viz-root><h1>VoiceGuard &mdash; voice agent compliance audit</h1>"
             f"<div class=muted>input <code>{E(run.get('input', ''))}</code> &middot; policies "
             f"<code>{E(run.get('policy_version', ''))}</code> &middot; judge <code>{E(run.get('judge', ''))}</code>"
             f" &middot; ledger <b class='{'ok' if rec_ok else 'sev-critical'}'>"
             f"{'reconciled: ' + str(reconciliation['verdicts_out']) + ' verdicts for ' + str(reconciliation['records_in']) + ' records' if rec_ok else 'FAILED'}"
             f"</b></div><div class=tiles>"]
    parts += [f"<div class=tile><div class=v>{v}</div><div class=l>{E(lab)}</div></div>" for v, lab in tiles]
    parts.append("</div>")

    pol_rows = [(p["policy_id"], p["calls"], f"{p['policy_id']} [{p.get('severity', '')}]: {p['calls']} calls")
                for p in summary["calls_by_policy"]]
    agents = summary["groups"]["agent_id"]
    agent_rows = [(k, v["rate"] * 100, f"{k}: {v['violations']} of {v['calls']} calls")
                  for k, v in sorted(agents.items(), key=lambda kv: -kv[1]["rate"])]
    parts.append("<div class=grid2><div><h2>Calls violating each policy</h2>"
                 + hbar(pol_rows) + "</div><div><h2>Violation rate by agent version</h2>"
                 + hbar(agent_rows, fmt=lambda v: f"{v:.1f}%") + "<h2>Verdicts</h2><table>"
                 + "".join(f"<tr><td>{E(k)}</td><td class=n>{v:,}</td></tr>" for k, v in st.items())
                 + "</table><h2>Violating calls by highest severity</h2><table>"
                 + "".join(f"<tr><td>{_sev(k)}</td><td class=n>{v:,}</td></tr>"
                           for k, v in summary["calls_by_max_severity"].items() if v)
                 + "</table></div></div>")

    layer = summary["by_layer"]
    parts.append("<h2>Layering</h2><table><tr><th>final at</th><th class=n>calls</th></tr>"
                 + "".join(f"<tr><td>{E(k)}</td><td class=n>{v:,}</td></tr>" for k, v in layer.items())
                 + "</table>")
    if summary["judge_dismissed_by_policy"] or summary["judge_rejected_items"]:
        parts.append("<p class=muted>Judge dismissals (allowed, non-critical only): "
                     + E(", ".join(f"{k} {v}" for k, v in summary["judge_dismissed_by_policy"].items()) or "none")
                     + " &middot; judge items rejected by the merge guard: "
                     + E(", ".join(f"{k} {v}" for k, v in summary["judge_rejected_items"].items()) or "none") + "</p>")

    if evals:
        parts.append("<h2>Accuracy on labelled data</h2><p class=muted>Holdout = frozen hand-written split never "
                     "tuned on (headline). Dev = split the rules were tuned on. Generated = synthetic "
                     "regression set written alongside the rules (consistency check, not accuracy evidence).</p>")
        for k, (name, ev) in enumerate(evals.items()):
            parts.append(_eval_table(name, ev, open_=k == 0))

    if bench:
        r = bench["rule_layer"]
        pj = bench["projection"]
        rows = [(k.replace("_", " "), v["calls_per_s"], v["per_call"]) for k, v in r.items()]
        parts.append("<h2>Performance</h2><p class=muted>" + E(
            f"{bench['data']['generated_calls']:,} generated calls, {bench['environment']['cpu']}, "
            f"{bench['environment']['logical_cpus']} logical CPUs, Python {bench['environment']['python']}") +
            "</p><table><tr><th>rule layer</th><th class=n>calls/s</th><th class=n>p50 ms</th>"
            "<th class=n>p95 ms</th><th class=n>p99 ms</th></tr>" +
            "".join(f"<tr><td>{E(a)}</td><td class=n>{b:,.0f}</td><td class=n>{c['p50_ms']}</td>"
                    f"<td class=n>{c['p95_ms']}</td><td class=n>{c['p99_ms']}</td></tr>" for a, b, c in rows) +
            "</table><table style='margin-top:12px'><tr><th>projection</th><th class=n>calls/day</th>"
            "<th class=n>judged/day</th><th class=n>cores at peak</th><th class=n>judge in-flight</th>"
            "<th>judge $/day</th></tr>" +
            "".join(f"<tr><td>{E(s)}</td><td class=n>{p['calls_per_day']:,}</td><td class=n>{p['judged_calls_per_day']:,}</td>"
                    f"<td class=n>{p['rule_layer_cores_at_peak']}</td><td class=n>{p['judge_in_flight_at_peak_p95']}</td>"
                    f"<td>{E(', '.join(f'{m} ${c:,.2f}' for m, c in p['judge_cost_usd_per_day'].items()))}</td></tr>"
                    for s, p in pj.items() if isinstance(p, dict)) + "</table>" +
            _projection_note(bench))

    flagged = [v for v in verdicts if v["status"] in ("VIOLATION", "REVIEW")]
    flagged.sort(key=lambda v: (-SEV_RANK.get(v["max_severity"] or "info", 0), v["record_index"]))
    parts.append(f"<h2>Flagged calls</h2><p class=muted>Showing {min(max_rows, len(flagged))} of "
                 f"{len(flagged):,}, highest severity first. PII evidence is masked.</p><table><tr><th>call</th>"
                 "<th>severity</th><th>policies</th><th>evidence</th></tr>")
    for v in flagged[:max_rows]:
        call = calls_by_id.get(v["call_id"], {})
        turns = call.get("turns", [])
        ev_html = []
        for f in v["findings"]:
            if not f["evidence"]:
                ev_html.append(f"<div><code>{E(f['policy_id'])}</code>: <span class=muted>{E(f['message'])}</span></div>")
            for s in f["evidence"][:2]:
                ev_html.append(f"<div><code>{E(f['policy_id'])}</code> [turn {s['turn']}] &ldquo;{E(s['text'])}&rdquo;"
                               + (f" <span class=muted>&mdash; {E(f['source'])}</span>" if f["source"] != "rule" else "")
                               + "</div>")
        pii = any(f["detector"] == "pii" for f in v["findings"])
        spans: dict[int, list[tuple[int, int]]] = {}
        for f in v["findings"]:
            for s in f["evidence"]:
                spans.setdefault(s["turn"], []).append((s["start"], s["end"]))
        transcript = "" if pii else "<details><summary class=muted>transcript</summary>" + "".join(
            f"<div><b>{E(t['speaker'])}</b>: {_highlight(redact_for_judge(t['text']), spans.get(i, []))}</div>"
            for i, t in enumerate(turns)) + "</details>"
        parts.append(f"<tr><td><code>{E(v['call_id'])}</code><div class=muted>{E(str((v.get('metadata') or {}).get('agent_id', '')))}"
                     f" &middot; {E(v['route']['layer'])}</div></td><td>{_sev(v['max_severity'])}"
                     f"<div class=muted>{E(v['status'])}</div></td>"
                     f"<td>{'<br>'.join(f'<code>{E(p)}</code>' for p in v['violated_policies'])}</td>"
                     f"<td>{''.join(ev_html)}{transcript}</td></tr>")
    parts.append("</table><p class=muted style='margin-top:24px'>Generated by VoiceGuard. Verdicts: "
                 "<code>verdicts.jsonl</code>; aggregates: <code>summary.json</code>.</p></div></body></html>")
    return "".join(parts)

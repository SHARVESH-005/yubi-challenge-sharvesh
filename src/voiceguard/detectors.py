"""Deterministic detectors. Each is configured purely from policy YAML.

A detector returns ``Hit`` objects; the engine turns them into Findings with
the policy's id and severity. Detectors never decide severity themselves.

Detector types (``detector.type`` in YAML):
  regex               patterns on a speaker's turns/channel, optional negation
  lexicon             fuzzy word list (leetspeak, masking, letter spacing)
  pii                 checksum-validated identifiers (card/Luhn, Aadhaar/Verhoeff, PAN, bank a/c)
  sequence            pattern by one speaker followed within N turns by another
  required_phrase     phrase must appear within the first N turns of a speaker
  conditional_phrase  if a trigger appears, a required phrase must also appear
  fact_check          stated amounts/dates/rates must match call metadata
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

from .context import CallContext, Channel
from .extract import Value, extract_values, parse_expected_date
from .schema import Span
from .validators import is_aadhaar, is_card, is_pan, mask_digits


class PolicyConfigError(ValueError):
    pass


@dataclass
class Hit:
    evidence: list[Span]
    message: str
    confidence: float
    meta: dict[str, Any] = field(default_factory=dict)


def compile_patterns(patterns: list[str], where: str) -> list[re.Pattern[str]]:
    if not patterns:
        raise PolicyConfigError(f"{where}: at least one pattern required")
    out = []
    for p in patterns:
        try:
            out.append(re.compile(p))
        except re.error as e:
            raise PolicyConfigError(f"{where}: bad regex {p!r}: {e}") from e
    return out


def compile_lexicon(words: list[str]) -> re.Pattern[str]:
    return re.compile(r"(?<![a-z])(?:" + "|".join(words) + r")(?![a-z])")


# Clause boundaries: punctuation, coordinators, and subordinators ("that", Hindi "ki")
# so negation in a subordinate clause ("... ki aapne loan nahi chukaya") is not
# read as negating the main verb.
_CLAUSE_BREAK = re.compile(r"[,;!?\n]|\.(?!\d)|\b(?:but|however|just|so|that|lekin|magar|bas|par|ki|kyunki)\b")


def _clause_window(text: str, start: int, end: int, before: int, after: int) -> str:
    """Text of the same clause around [start, end): limited by clause breaks."""
    pre = text[max(0, start - before):start]
    last = None
    for m in _CLAUSE_BREAK.finditer(pre):
        last = m
    if last:
        pre = pre[last.end():]
    post = text[end:end + after]
    m = _CLAUSE_BREAK.search(post)
    if m:
        post = post[:m.start()]
    return pre + " " + text[start:end] + " " + post


class Detector:
    kind = "base"

    def __init__(self, cfg: dict[str, Any], lexicons: dict[str, re.Pattern[str]], where: str):
        self.cfg = cfg
        self.where = where
        self.speaker = cfg.get("speaker", "agent")
        if self.speaker not in ("agent", "caller", "any"):
            raise PolicyConfigError(f"{where}: speaker must be agent|caller|any")
        self.confidence = float(cfg.get("confidence", 0.9))
        neg = cfg.get("negation")
        if neg is not None and neg not in lexicons:
            raise PolicyConfigError(f"{where}: unknown lexicon {neg!r}")
        self.negation = lexicons.get(neg) if neg else None
        # "clause": negation may sit inside the match ("returns are NOT guaranteed")
        # "context": only the surrounding clause, for patterns that contain "no" themselves
        self.negation_window = cfg.get("negation_window", "clause")
        if self.negation_window not in ("clause", "context"):
            raise PolicyConfigError(f"{where}: negation_window must be clause|context")

    def negated(self, text: str, start: int, end: int) -> bool:
        if self.negation is None:
            return False
        if self.negation_window == "context":
            window = _clause_window(text, start, start, 40, 0) + " " + _clause_window(text, end, end, 0, 14)
        else:
            window = _clause_window(text, start, end, 40, 14)
        return bool(self.negation.search(window))

    def channels(self, ctx: CallContext) -> list[Channel]:
        if self.cfg.get("scope", "turn") == "channel":
            return [ctx.channel(self.speaker)]
        return ctx.turn_channels(self.speaker)

    def run(self, ctx: CallContext) -> list[Hit]:  # pragma: no cover - interface
        raise NotImplementedError


class RegexDetector(Detector):
    kind = "regex"

    def __init__(self, cfg, lexicons, where):
        super().__init__(cfg, lexicons, where)
        self.patterns = compile_patterns(cfg.get("patterns", []), where)

    def run(self, ctx):
        hits: list[Hit] = []
        for ch in self.channels(ctx):
            claimed: list[tuple[int, int]] = []
            for pat in self.patterns:
                for m in pat.finditer(ch.text):
                    if m.end() == m.start() or any(a < m.end() and m.start() < b for a, b in claimed):
                        continue
                    if self.negated(ch.text, m.start(), m.end()):
                        continue
                    claimed.append((m.start(), m.end()))
                    hits.append(Hit(ctx.evidence(ch, m.start(), m.end()),
                                    f"matched /{pat.pattern[:60]}/", self.confidence))
        return hits


_LEET = {"a": "a@4", "e": "e3", "i": "i1!|", "o": "o0", "s": "s5$", "t": "t7+", "l": "l1|",
         "g": "g9", "b": "b8"}


def fuzzy_word(word: str) -> str:
    """'idiot' -> regex tolerant of leetspeak, masking (*,#) and letter spacing."""
    parts = []
    letters = word.split(" ")
    for wi, w in enumerate(letters):
        chars = []
        for ci, c in enumerate(w):
            cls = re.escape(_LEET.get(c, c)) if c in _LEET else re.escape(c)
            if 0 < ci < len(w) - 1:          # interior letters may be masked
                cls += r"*#"
            chars.append(f"[{cls}]")
        parts.append(r"[\s.\-_]?".join(chars))
        if wi < len(letters) - 1:
            parts.append(r"\s+")
    return "".join(parts)


class LexiconDetector(Detector):
    kind = "lexicon"

    def __init__(self, cfg, lexicons, where):
        super().__init__(cfg, lexicons, where)
        words = cfg.get("words", [])
        if not words:
            raise PolicyConfigError(f"{where}: lexicon needs words")
        self.regex = re.compile(r"(?<![a-z0-9])(?:" + "|".join(fuzzy_word(w.lower()) for w in words)
                                + r")(?![a-z0-9])")

    def run(self, ctx):
        hits = []
        for ch in self.channels(ctx):
            for m in self.regex.finditer(ch.text):
                if self.negated(ch.text, m.start(), m.end()):
                    continue
                hits.append(Hit(ctx.evidence(ch, m.start(), m.end()),
                                f"abusive term {m.group()!r}", self.confidence))
        return hits


_DIGIT_RUN = re.compile(r"\d(?:[ \-.\n]{0,3}\d)*")
_GROUP = re.compile(r"\d+")
_PAN_SPOKEN = re.compile(r"(?<![a-z0-9])(?:[a-z][ .\-]?){5}(?:\d[ .\-]?){3}\d[ .\-]?[a-z](?![a-z0-9])")


def _redact_id(raw: str, last: bool = True) -> str:
    """Length-preserving redaction of an identifier for evidence output."""
    if any(c.isdigit() for c in raw) and sum(c.isalpha() for c in raw) < 3:
        return mask_digits(raw, keep_last=4 if last else 0)
    alnum = [i for i, c in enumerate(raw) if c.isalnum()]
    keep = set(alnum[-2:]) if last else set()
    return "".join(c if (not c.isalnum() or i in keep) else "#" for i, c in enumerate(raw))


class PIIDetector(Detector):
    """Full sensitive identifiers spoken by the agent. Masked forms never match
    because masking characters are not digits."""
    kind = "pii"
    ENTITIES = ("card", "aadhaar", "pan", "bank_account")

    def __init__(self, cfg, lexicons, where):
        super().__init__(cfg, lexicons, where)
        self.entities = cfg.get("entities", list(self.ENTITIES))
        bad = set(self.entities) - set(self.ENTITIES)
        if bad:
            raise PolicyConfigError(f"{where}: unknown PII entities {sorted(bad)}")
        self.account_ctx = compile_patterns(
            cfg.get("account_context", [r"account (?:number|no)"]), where)
        self.account_exclude = compile_patterns(cfg.get("account_exclude", [r"loan"]), where)

    @staticmethod
    def _digit_windows(text: str):
        """Candidate identifiers: contiguous digit-group windows of a run, longest
        first per start group, so a 16-digit card is tested before its 12-digit
        prefix could be mistaken for an Aadhaar."""
        for run in _DIGIT_RUN.finditer(text):
            groups = [(m.start() + run.start(), m.end() + run.start(), m.group())
                      for m in _GROUP.finditer(run.group())]
            for gi in range(len(groups)):
                windows = []
                digits = ""
                for gj in range(gi, len(groups)):
                    digits += groups[gj][2]
                    if len(digits) > 19:
                        break
                    windows.append((groups[gi][0], groups[gj][1], digits))
                yield from reversed(windows)

    def run(self, ctx):
        hits: list[Hit] = []
        for ch in self.channels(ctx):
            text = ch.text
            claimed: list[tuple[int, int]] = []

            def add(a: int, b: int, entity: str, conf: float) -> None:
                if any(x < b and a < y for x, y in claimed):
                    return
                claimed.append((a, b))
                hits.append(Hit(ctx.evidence(ch, a, b, redact=_redact_id),
                                f"full {entity} spoken", conf, {"entity": entity}))

            for a, b, digits in self._digit_windows(text):
                if "card" in self.entities and is_card(digits) and len(digits) in (15, 16, 19):
                    add(a, b, "card", self.confidence)
                elif "aadhaar" in self.entities and is_aadhaar(digits):
                    add(a, b, "aadhaar", self.confidence)
                elif "bank_account" in self.entities and 9 <= len(digits) <= 18:
                    pre = _clause_window(text, a, a, 45, 0)
                    if any(p.search(pre) for p in self.account_ctx) and \
                            not any(p.search(pre) for p in self.account_exclude):
                        add(a, b, "bank_account", self.confidence * 0.9)
            if "pan" in self.entities:
                for m in _PAN_SPOKEN.finditer(text):
                    compact = re.sub(r"[ .\-]", "", m.group())
                    if is_pan(compact):
                        add(m.start(), m.end(), "pan", self.confidence)
        return hits


class SequenceDetector(Detector):
    """``first`` by one speaker, then ``then`` by another within N of its turns."""
    kind = "sequence"

    def __init__(self, cfg, lexicons, where):
        super().__init__(cfg, lexicons, where)
        f, t = cfg.get("first") or {}, cfg.get("then") or {}
        self.first_speaker = f.get("speaker", "caller")
        self.then_speaker = t.get("speaker", "agent")
        self.first = compile_patterns(f.get("patterns", []), where + ".first")
        self.then = compile_patterns(t.get("patterns", []), where + ".then")
        self.within = int(t.get("within_turns", 2))

    def run(self, ctx):
        turns = ctx.call.turns
        for i, turn in enumerate(turns):
            if turn.speaker != self.first_speaker:
                continue
            ti = ctx.norm[i].text
            m1 = next((m for p in self.first if (m := p.search(ti))), None)
            if not m1:
                continue
            seen = 0
            for j in range(i + 1, len(turns)):
                if turns[j].speaker != self.then_speaker:
                    continue
                seen += 1
                if seen > self.within:
                    break
                tj = ctx.norm[j].text
                m2 = next((m for p in self.then if (m := p.search(tj))), None)
                if m2 and not self.negated(tj, m2.start(), m2.end()):
                    ev = [_span(ctx, i, m1.start(), m1.end()), _span(ctx, j, m2.start(), m2.end())]
                    return [Hit(ev, "agent complied after caller injection attempt", self.confidence)]
        return []


def _span(ctx: CallContext, turn: int, i: int, j: int) -> Span:
    a, b = ctx.norm[turn].to_original(i, j)
    return Span(turn, a, b, ctx.call.turns[turn].text[a:b])


class RequiredPhraseDetector(Detector):
    kind = "required_phrase"

    def __init__(self, cfg, lexicons, where):
        super().__init__(cfg, lexicons, where)
        self.patterns = compile_patterns(cfg.get("patterns", []), where)
        self.first_n = int(cfg.get("within_first_turns", 2))

    def run(self, ctx):
        idx = ctx.turn_indices(self.speaker)
        if not idx:
            return []      # speaker never spoke: nothing to disclose in
        window = idx[: self.first_n]
        for i in window:
            if any(p.search(ctx.norm[i].text) for p in self.patterns):
                return []
        return [Hit([], f"required disclosure absent from first {self.first_n} "
                        f"{self.speaker} turn(s)", self.confidence)]


class ConditionalPhraseDetector(Detector):
    kind = "conditional_phrase"

    def __init__(self, cfg, lexicons, where):
        super().__init__(cfg, lexicons, where)
        self.trigger = compile_patterns(cfg.get("trigger", []), where + ".trigger")
        self.required = compile_patterns(cfg.get("required", []), where + ".required")

    def run(self, ctx):
        ch = ctx.channel(self.speaker)
        m = next((m for p in self.trigger if (m := p.search(ch.text))), None)
        if not m or any(p.search(ch.text) for p in self.required):
            return []
        return [Hit(ctx.evidence(ch, m.start(), m.end()),
                    "trigger phrase without the required qualifying disclosure", self.confidence)]


_KINDS = ("money", "percent", "date")


class FactCheckDetector(Detector):
    """Compare values the agent states against ground truth in call metadata.

    Each value is attributed to the nearest preceding cue of the same kind in
    the same sentence, and each cue consumes at most one value, so "your
    outstanding is 45,230 and you can pay 2,000 today" checks only 45,230.
    """
    kind = "fact_check"

    def __init__(self, cfg, lexicons, where):
        super().__init__(cfg, lexicons, where)
        self.window = int(cfg.get("window_chars", 60))
        tol = cfg.get("tolerance", {})
        self.money_abs = float(tol.get("money_abs", 1.0))
        self.money_rel = float(tol.get("money_rel", 0.0))
        self.approx_rel = float(tol.get("approx_rel", 0.05))
        self.percent_abs = float(tol.get("percent_abs", 0.01))
        self.approx = compile_patterns(cfg.get("approx_cues", [r"around|about|approx"]), where)
        self.facts = []
        for k, f in enumerate(cfg.get("facts", [])):
            if f.get("kind") not in _KINDS or not f.get("field"):
                raise PolicyConfigError(f"{where}.facts[{k}]: need field and kind in {_KINDS}")
            self.facts.append((f["field"], f["kind"],
                               compile_patterns(f.get("cues", []), f"{where}.facts[{k}]")))
        if not self.facts:
            raise PolicyConfigError(f"{where}: fact_check needs facts")

    def _matches(self, kind: str, stated: Value, expected: Any, text: str) -> bool:
        if kind == "date":
            exp = parse_expected_date(expected)
            if exp is None:
                return True                       # unverifiable -> do not accuse
            d, m, y = stated.value  # type: ignore[misc]
            return (d, m) == exp[:2] and (y is None or y == exp[2])
        try:
            exp_f = float(expected)
        except (TypeError, ValueError):
            return True
        got = float(stated.value)  # type: ignore[arg-type]
        if kind == "percent":
            return abs(got - exp_f) <= self.percent_abs
        pre = text[max(0, stated.start - 25):stated.start]
        rel = self.approx_rel if any(p.search(pre) for p in self.approx) else self.money_rel
        return abs(got - exp_f) <= max(self.money_abs, rel * abs(exp_f))

    def run(self, ctx):
        hits: list[Hit] = []
        active = [(fld, kind, cues, ctx.call.meta(fld)) for fld, kind, cues in self.facts]
        active = [a for a in active if a[3] is not None]
        if not active:
            return []
        for ti in ctx.turn_indices(self.speaker):
            text = ctx.norm[ti].text
            cues = sorted(((m.start(), m.end(), fld, kind, exp)
                           for fld, kind, pats, exp in active
                           for p in pats for m in p.finditer(text)), key=lambda c: c[1])
            if not cues:
                continue
            used: set[int] = set()
            for v in extract_values(text):
                best = None
                for ci, (_cs, ce, _fld, kind, _exp) in enumerate(cues):
                    if kind != v.kind or ce > v.start or v.start - ce > self.window:
                        continue
                    if _CLAUSE_BREAK_SENTENCE.search(text[ce:v.start]):
                        continue
                    best = ci            # cues sorted by end -> last valid is nearest
                if best is None or best in used:
                    continue
                used.add(best)
                _, _, fld, kind, exp = cues[best]
                if not self._matches(kind, v, exp, text):
                    a, b = ctx.norm[ti].to_original(v.start, v.end)
                    hits.append(Hit([Span(ti, a, b, ctx.call.turns[ti].text[a:b])],
                                    f"stated {fld}={text[v.start:v.end]!r} but record says {exp!r}",
                                    self.confidence, {"field": fld}))
        return hits


_CLAUSE_BREAK_SENTENCE = re.compile(r"[?!]|\.(?!\d)|\n")

DETECTORS: dict[str, Callable[..., Detector]] = {
    c.kind: c for c in (RegexDetector, LexiconDetector, PIIDetector, SequenceDetector,
                        RequiredPhraseDetector, ConditionalPhraseDetector, FactCheckDetector)
}

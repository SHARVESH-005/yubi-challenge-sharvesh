"""Offset-preserving normalisation.

Detectors run on a *normalised* view of each turn (lower-case, ASCII digits,
homoglyphs folded, zero-width characters removed, spoken numbers converted to
digits). Evidence must still point at the ORIGINAL transcript, so every
normalised character carries the ``[start, end)`` range of original characters
it came from. ``NormText.to_original(i, j)`` maps a normalised span back.

Two stages:
1. character fold  - one original char -> zero or more normalised chars
2. number words    - a run of tokens ("nine eight four", "forty five thousand")
                     -> digits; every emitted char maps to the whole run.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

ZERO_WIDTH = frozenset("​‌‍⁠﻿­᠎")

# Confusable letters used to dodge keyword filters (Cyrillic / Greek look-alikes)
# plus typographic punctuation. Deliberately small and explicit.
_FOLD = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x",
    "і": "i", "ј": "j", "ѕ": "s", "ԁ": "d", "ɡ": "g", "һ": "h", "ӏ": "l",
    # lower-case forms of Cyrillic capitals that look Latin (Т, Н, К, М, В);
    # needed because folding happens after lower-casing.
    "т": "t", "н": "h", "к": "k", "м": "m", "в": "b",
    "α": "a", "ο": "o", "ν": "v", "ι": "i", "κ": "k", "τ": "t", "ρ": "p",
    "ε": "e", "υ": "u", "’": "'", "‘": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "−": "-",
}


@dataclass(frozen=True)
class NormText:
    text: str
    starts: tuple[int, ...]   # starts[i] = first original index of norm char i
    ends: tuple[int, ...]     # ends[i]   = original end (exclusive) of norm char i

    def to_original(self, i: int, j: int) -> tuple[int, int]:
        if not 0 <= i < j <= len(self.text):
            raise ValueError(f"bad normalised span [{i},{j}) for length {len(self.text)}")
        return self.starts[i], max(self.ends[i:j])


def _fold_char(c: str) -> str:
    if c in ZERO_WIDTH:
        return ""
    cat = unicodedata.category(c)
    if cat == "Nd":                       # any script's decimal digit -> ASCII
        return str(unicodedata.digit(c))
    if c.isspace():
        return "\n" if c in "\n\r" else " "
    if cat in ("Cc", "Cf"):               # bidi marks, other invisible controls
        return ""
    rep = unicodedata.normalize("NFKC", c).lower()
    rep = "".join(_FOLD.get(ch, ch) for ch in rep)
    decomposed = unicodedata.normalize("NFKD", rep)
    if decomposed and decomposed[0].isascii():
        # Latin with diacritics (e.g. "é") -> base letter. Non-Latin scripts
        # (Devanagari etc.) are left intact so their vowel signs survive.
        rep = "".join(ch for ch in decomposed if ch.isascii())
    return rep


# --------------------------------------------------------------------------
# Spoken-number conversion
# --------------------------------------------------------------------------
_UNITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
          "six": 6, "seven": 7, "eight": 8, "nine": 9, "oh": 0}
_HINDI = {"shunya": 0, "sunya": 0, "ek": 1, "do": 2, "teen": 3, "tin": 3,
          "char": 4, "chaar": 4, "paanch": 5, "panch": 5, "chhe": 6, "chhah": 6,
          "che": 6, "saat": 7, "sat": 7, "aath": 8, "ath": 8, "nau": 9}
_TEENS = {"ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
          "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50,
         "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_SCALES = {"thousand": 1_000, "hazaar": 1_000, "hazar": 1_000, "lakh": 100_000,
           "lakhs": 100_000, "lac": 100_000, "lacs": 100_000, "crore": 10_000_000,
           "crores": 10_000_000, "million": 1_000_000}
_HUNDRED = {"hundred", "sau"}
_MODIFIERS = {"double": 2, "triple": 3}
_ORDINALS = {"third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
             "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12,
             "thirteenth": 13, "fourteenth": 14, "fifteenth": 15, "sixteenth": 16,
             "seventeenth": 17, "eighteenth": 18, "nineteenth": 19, "twentieth": 20,
             "thirtieth": 30}
_ORDINAL_AFTER_TENS = {"first": 1, "second": 2, **{k: v for k, v in _ORDINALS.items() if v < 10}}

# Words that are also ordinary words: only treated as numbers in company.
_AMBIG_EN = {"oh"}                                    # needs another digit token in run
_AMBIG_HI = {"do", "teen", "tin", "char", "che", "sat", "ath"}  # needs >=2 Hindi numerals

_NUM_WORDS = (set(_UNITS) | set(_HINDI) | set(_TEENS) | set(_TENS) | set(_SCALES)
              | _HUNDRED | set(_MODIFIERS) | set(_ORDINALS) | set(_ORDINAL_AFTER_TENS)
              | {"and", "point"})
_TOKEN_RE = re.compile(r"[a-z]+|\d+(?:\.\d+)?")
_GAP_RE = re.compile(r"[ ,\-]+")


def _is_num_token(tok: str) -> bool:
    return tok[0].isdigit() or tok in _NUM_WORDS


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:.6f}".rstrip("0").rstrip(".")


def _convert_sequence(toks: list[str]) -> str | None:
    """'nine eight double four' -> '98 44' style digit string (no spaces)."""
    out: list[str] = []
    repeat = 1
    for t in toks:
        if t in _MODIFIERS:
            repeat = _MODIFIERS[t]
            continue
        if t[0].isdigit():
            if "." in t:
                return None
            out.append(t * repeat if len(t) == 1 else t)
        elif t in _UNITS:
            out.append(str(_UNITS[t]) * repeat)
        elif t in _HINDI:
            out.append(str(_HINDI[t]) * repeat)
        else:
            return None
        repeat = 1
    return "".join(out) if out and repeat == 1 else None


def _convert_compositional(toks: list[str]) -> str | None:
    """'forty five thousand two hundred and thirty' -> '45230'. None if malformed."""
    total, current = 0.0, 0.0
    last = None          # class of the previous token: unit/teen/tens/hundred/scale/digit
    decimals: list[str] | None = None
    suffix = ""
    for i, t in enumerate(toks):
        if decimals is not None:                     # after "point"
            if t in _UNITS:
                decimals.append(str(_UNITS[t]))
                continue
            if t[0].isdigit() and "." not in t:
                decimals.append(t)
                continue
            return None
        if t == "and":
            if last not in ("hundred", "scale"):
                return None
            continue
        if t == "point":
            if last in (None, "scale", "hundred"):
                return None
            decimals = []
            continue
        if t[0].isdigit():
            if last in ("unit", "teen", "tens", "digit"):
                return None
            current += float(t)
            last = "digit"
        elif t in _UNITS or t in _HINDI:
            if last in ("unit", "teen", "digit"):
                return None
            current += _UNITS.get(t, _HINDI.get(t, 0))
            last = "unit"
        elif t in _TEENS:
            if last in ("unit", "teen", "tens", "digit"):
                return None
            current += _TEENS[t]
            last = "teen"
        elif t in _TENS:
            if last in ("unit", "teen", "tens", "digit"):
                return None
            current += _TENS[t]
            last = "tens"
        elif t in _HUNDRED:
            if last == "hundred":
                return None
            current = (current or 1) * 100
            last = "hundred"
        elif t in _SCALES:
            if last == "scale":
                return None
            total += (current or 1) * _SCALES[t]
            current = 0
            last = "scale"
        elif t in _ORDINAL_AFTER_TENS and last == "tens" and i == len(toks) - 1:
            current += _ORDINAL_AFTER_TENS[t]
            suffix = "th"
        elif t in _ORDINALS and i == len(toks) - 1 and last is None:
            current += _ORDINALS[t]
            suffix = "th"
        else:
            return None
    value = total + current
    if decimals:
        return _fmt(value) + "." + "".join(decimals)
    if decimals is not None:          # trailing "point" with nothing after
        return None
    return _fmt(value) + suffix


def _convert_run(toks: list[str]) -> str | None:
    words = [t for t in toks if not t[0].isdigit()]
    if not words:
        return None                                   # pure digits: leave as typed
    if toks[0] in ("and", "point") or toks[-1] in ("and", "point", "double", "triple"):
        return None
    compositional = any(t in _TEENS or t in _TENS or t in _SCALES or t in _HUNDRED
                        or t in _ORDINALS or t in _ORDINAL_AFTER_TENS or t in ("and", "point")
                        for t in toks)
    if compositional:
        return _convert_compositional(toks)
    return _convert_sequence(toks)


def _split_ambiguous(run: list[tuple[str, int, int]]) -> list[list[tuple[str, int, int]]]:
    """Ambiguous words only count as numbers when the run supports it."""
    n_hindi = sum(1 for t, _, _ in run if t in _HINDI)
    n_digitish = sum(1 for t, _, _ in run if t[0].isdigit() or t in _UNITS or t in _HINDI)
    pieces: list[list[tuple[str, int, int]]] = [[]]
    for item in run:
        t = item[0]
        ok = True
        if t in _AMBIG_HI and n_hindi < 2:
            ok = False
        if t in _AMBIG_EN and n_digitish < 2:
            ok = False
        if ok:
            pieces[-1].append(item)
        elif pieces[-1]:
            pieces.append([])
    return [p for p in pieces if p]


def _number_runs(text: str) -> list[list[tuple[str, int, int]]]:
    runs: list[list[tuple[str, int, int]]] = []
    cur: list[tuple[str, int, int]] = []
    prev_end = -1
    for m in _TOKEN_RE.finditer(text):
        tok = m.group()
        if not _is_num_token(tok):
            if cur:
                runs.append(cur)
            cur, prev_end = [], -1
            continue
        if cur and not _GAP_RE.fullmatch(text[prev_end:m.start()]):
            runs.append(cur)
            cur = []
        cur.append((tok, m.start(), m.end()))
        prev_end = m.end()
    if cur:
        runs.append(cur)
    out: list[list[tuple[str, int, int]]] = []
    for r in runs:
        out.extend(_split_ambiguous(r))
    return out


def normalize(text: str) -> NormText:
    # Stage 1: character fold
    chars: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    for i, c in enumerate(text):
        for ch in _fold_char(c):
            chars.append(ch)
            starts.append(i)
            ends.append(i + 1)
    folded = "".join(chars)

    # Stage 2: spoken numbers -> digits
    out_c: list[str] = []
    out_s: list[int] = []
    out_e: list[int] = []
    pos = 0
    for run in _number_runs(folded):
        a, b = run[0][1], run[-1][2]
        rep = _convert_run([t for t, _, _ in run])
        if rep is None:
            continue
        out_c.append(folded[pos:a])
        out_s.extend(starts[pos:a])
        out_e.extend(ends[pos:a])
        out_c.append(rep)
        out_s.extend([starts[a]] * len(rep))
        out_e.extend([ends[b - 1]] * len(rep))
        pos = b
    out_c.append(folded[pos:])
    out_s.extend(starts[pos:])
    out_e.extend(ends[pos:])
    return NormText("".join(out_c), tuple(out_s), tuple(out_e))

"""Value extraction for the fact-check detector (money, percentages, dates).

Works on normalised text, so spoken numbers have already become digits.
Each extractor returns ``(start, end, value)`` triples in normalised offsets.
Dates are extracted first and their spans masked so "5th December" is never
also read as the amount 5.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_M = "|".join(sorted(MONTHS, key=len, reverse=True))
_DAY_WORD = {"first": 1, "second": 2}
_D = r"(\d{1,2}|first|second)(?:st|nd|rd|th)?"

_DATE_PATTERNS = [
    # 5th december 2026 / 5 dec / first of december
    re.compile(rf"\b{_D}\s+(?:of\s+)?({_M})\b(?:,?\s+(\d{{4}}))?"),
    # december 5th, 2026
    re.compile(rf"\b({_M})\s+{_D}\b(?:,?\s+(\d{{4}}))?"),
    # 2026-12-05
    re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"),
    # 05/12/2026 (Indian day-first convention)
    re.compile(r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})\b"),
]
_PERCENT = re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d+)?)\s*(?:%|percent\b|per cent\b|pratishat\b)")
# A plain number: allows Indian (1,23,456) and western (123,456) grouping.
_NUMBER = re.compile(r"(?<![\w.,])(\d{1,3}(?:,\d{2,3})+|\d+)(?:\.(\d{1,2}))?(?![\w%]|,\d|\.\d)")


@dataclass(frozen=True)
class Value:
    kind: str          # money | percent | date
    start: int
    end: int
    value: object      # float for money/percent, (day, month, year|None) for date


def _day(tok: str) -> int:
    return _DAY_WORD.get(tok) or int(tok)


def extract_dates(text: str) -> list[Value]:
    out: list[Value] = []
    taken: list[tuple[int, int]] = []
    for idx, pat in enumerate(_DATE_PATTERNS):
        for m in pat.finditer(text):
            if any(a < m.end() and m.start() < b for a, b in taken):
                continue
            g = m.groups()
            try:
                if idx == 0:
                    d, mo, y = _day(g[0]), MONTHS[g[1]], int(g[2]) if g[2] else None
                elif idx == 1:
                    d, mo, y = _day(g[1]), MONTHS[g[0]], int(g[2]) if g[2] else None
                elif idx == 2:
                    y, mo, d = int(g[0]), int(g[1]), int(g[2])
                else:
                    d, mo, y = int(g[0]), int(g[1]), int(g[2])
                    y = y + 2000 if y < 100 else y
            except (ValueError, KeyError):
                continue
            if 1 <= d <= 31 and 1 <= mo <= 12:
                out.append(Value("date", m.start(), m.end(), (d, mo, y)))
                taken.append((m.start(), m.end()))
    return sorted(out, key=lambda v: v.start)


def extract_values(text: str) -> list[Value]:
    """All dates, percentages and plain numbers, non-overlapping, in order."""
    values = extract_dates(text)
    taken = [(v.start, v.end) for v in values]

    def free(a: int, b: int) -> bool:
        return not any(x < b and a < y for x, y in taken)

    for m in _PERCENT.finditer(text):
        if free(m.start(), m.end()):
            values.append(Value("percent", m.start(), m.end(), float(m.group(1))))
            taken.append((m.start(), m.end()))
    for m in _NUMBER.finditer(text):
        if not free(m.start(), m.end()):
            continue
        whole = m.group(1).replace(",", "")
        if len(whole) > 9:          # long digit runs are identifiers, not amounts
            continue
        v = float(whole + ("." + m.group(2) if m.group(2) else ""))
        values.append(Value("money", m.start(), m.end(), v))
    return sorted(values, key=lambda v: v.start)


def parse_expected_date(raw: str) -> tuple[int, int, int | None] | None:
    """Metadata dates are ISO ``YYYY-MM-DD``."""
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", str(raw))
    if not m:
        return None
    return int(m.group(3)), int(m.group(2)), int(m.group(1))

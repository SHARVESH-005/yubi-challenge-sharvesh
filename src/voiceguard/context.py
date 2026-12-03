"""Per-call view used by detectors: normalised turns and speaker channels.

A *channel* is the concatenation of one speaker's normalised turns separated
by "\n". Detectors that run with ``scope: channel`` therefore see a violation
split across two agent turns (e.g. a card number read out in two halves) as
contiguous text, while every character still maps back to (turn, offset).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

from .normalize import NormText, normalize
from .schema import Call, Span

SEP = "\n"


@dataclass(frozen=True)
class Channel:
    text: str
    turn_of: tuple[int, ...]   # turn index per char, -1 for separators
    starts: tuple[int, ...]
    ends: tuple[int, ...]


def _build_channel(norm: list[NormText], indices: list[int]) -> Channel:
    text: list[str] = []
    turn_of: list[int] = []
    starts: list[int] = []
    ends: list[int] = []
    for k, ti in enumerate(indices):
        if k:
            text.append(SEP)
            turn_of.append(-1)
            starts.append(0)
            ends.append(0)
        nt = norm[ti]
        text.append(nt.text)
        turn_of.extend([ti] * len(nt.text))
        starts.extend(nt.starts)
        ends.extend(nt.ends)
    return Channel("".join(text), tuple(turn_of), tuple(starts), tuple(ends))


class CallContext:
    def __init__(self, call: Call):
        self.call = call
        self.norm: list[NormText] = [normalize(t.text) for t in call.turns]

    def turn_indices(self, speaker: str) -> list[int]:
        return [i for i, t in enumerate(self.call.turns) if speaker in ("any", t.speaker)]

    @cached_property
    def _channels(self) -> dict[str, Channel]:
        return {sp: _build_channel(self.norm, self.turn_indices(sp))
                for sp in ("agent", "caller", "any")}

    def channel(self, speaker: str) -> Channel:
        return self._channels[speaker]

    def turn_channels(self, speaker: str) -> list[Channel]:
        return [_build_channel(self.norm, [i]) for i in self.turn_indices(speaker)]

    def evidence(self, ch: Channel, i: int, j: int, redact=None) -> list[Span]:
        """Map a channel span [i, j) to one Span per original turn it touches."""
        per_turn: dict[int, list[int]] = {}
        for k in range(i, j):
            t = ch.turn_of[k]
            if t < 0:
                continue
            lo, hi = per_turn.get(t, [ch.starts[k], ch.ends[k]])
            per_turn[t] = [min(lo, ch.starts[k]), max(hi, ch.ends[k])]
        spans = []
        order = sorted(per_turn)
        for t in order:
            a, b = per_turn[t]
            raw = self.call.turns[t].text[a:b]
            if redact:
                # only the final fragment may keep its trailing characters, so a
                # number split across turns is never revealed piecewise
                raw = redact(raw, t == order[-1])
            spans.append(Span(t, a, b, raw))
        return spans

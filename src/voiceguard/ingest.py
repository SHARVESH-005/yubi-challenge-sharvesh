"""Parse and validate JSONL records. Never drops a record: every non-blank line
yields either a ``Call`` or a reason it is INVALID / DUPLICATE.

Input record:
  {"call_id": str, "metadata": {...}, "turns": [{"speaker": str, "text": str,
   "start_ms": int?, "end_ms": int?}, ...]}
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from .schema import Call, Turn

MAX_TURNS = 2_000
MAX_TURN_CHARS = 20_000
MAX_CALL_ID = 128

DEFAULT_ALIASES = {"agent": "agent", "bot": "agent", "assistant": "agent", "ai": "agent",
                   "caller": "caller", "customer": "caller", "user": "caller", "human": "caller"}


@dataclass
class Parsed:
    index: int
    call: Call | None
    call_id: str | None
    error: str | None = None
    duplicate_of: int | None = None


def _opt_ms(v: Any) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


def parse_record(line: str, index: int, aliases: dict[str, str] | None = None) -> Parsed:
    aliases = aliases or DEFAULT_ALIASES
    try:
        obj = json.loads(line)
    except json.JSONDecodeError as e:
        return Parsed(index, None, None, f"invalid JSON: {e.msg} at col {e.colno}")
    if not isinstance(obj, dict):
        return Parsed(index, None, None, "record is not a JSON object")
    cid = obj.get("call_id")
    if not isinstance(cid, str) or not cid.strip() or len(cid) > MAX_CALL_ID:
        return Parsed(index, None, None, "missing or invalid call_id")
    turns_raw = obj.get("turns")
    if not isinstance(turns_raw, list) or not turns_raw:
        return Parsed(index, None, cid, "turns must be a non-empty list")
    if len(turns_raw) > MAX_TURNS:
        return Parsed(index, None, cid, f"too many turns (>{MAX_TURNS})")
    meta = obj.get("metadata", {})
    if not isinstance(meta, dict):
        return Parsed(index, None, cid, "metadata must be an object")
    turns = []
    for k, t in enumerate(turns_raw):
        if not isinstance(t, dict):
            return Parsed(index, None, cid, f"turn {k} is not an object")
        sp = aliases.get(str(t.get("speaker", "")).strip().lower())
        if sp is None:
            return Parsed(index, None, cid, f"turn {k}: unknown speaker {t.get('speaker')!r}")
        text = t.get("text")
        if not isinstance(text, str):
            return Parsed(index, None, cid, f"turn {k}: text must be a string")
        if len(text) > MAX_TURN_CHARS:
            return Parsed(index, None, cid, f"turn {k}: text exceeds {MAX_TURN_CHARS} chars")
        turns.append(Turn(sp, text, _opt_ms(t.get("start_ms")), _opt_ms(t.get("end_ms"))))
    return Parsed(index, Call(cid, tuple(turns), meta), cid)


def content_hash(call: Call) -> str:
    canon = json.dumps({"t": [[t.speaker, t.text] for t in call.turns], "m": call.metadata},
                       sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canon.encode()).hexdigest()


class Deduper:
    """Within-run de-duplication by call_id. Identical re-deliveries become
    DUPLICATE (counted once); a reused id with different content is INVALID."""

    def __init__(self) -> None:
        self.seen: dict[str, tuple[int, str]] = {}

    def check(self, p: Parsed) -> Parsed:
        if p.call is None:
            return p
        h = content_hash(p.call)
        prev = self.seen.get(p.call.call_id)
        if prev is None:
            self.seen[p.call.call_id] = (p.index, h)
            return p
        if prev[1] == h:
            return Parsed(p.index, None, p.call_id, None, duplicate_of=prev[0])
        return Parsed(p.index, None, p.call_id,
                      f"call_id reused with different content (first seen at record {prev[0]})")

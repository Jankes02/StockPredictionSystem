"""
Point-in-time universe membership (e.g. the DJIA since 2016).

Membership is keyed by *entity*, not ticker: a company keeps one id across
renames (UTX -> RTX), while a recycled ticker belongs to two entities (the
old DuPont `DD_OLD` vs DowDuPont / DuPont de Nemours `DWDP`). Intervals are
inclusive trading dates; an empty `end` means "still a member".
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd


@dataclass(frozen=True)
class MembershipRow:
    entity: str
    symbol: str
    alpaca_symbol: str
    ciks: Tuple[str, ...]
    start: pd.Timestamp
    end: Optional[pd.Timestamp]
    notes: str = ""

    def contains(self, date: pd.Timestamp) -> bool:
        return self.start <= date and (self.end is None or date <= self.end)


class Universe:
    def __init__(self, rows: Sequence[MembershipRow]):
        if not rows:
            raise ValueError("empty universe")
        self.rows: List[MembershipRow] = sorted(rows, key=lambda r: (r.entity, r.start))
        self._by_entity: Dict[str, List[MembershipRow]] = {}
        for r in self.rows:
            self._by_entity.setdefault(r.entity, []).append(r)

    @classmethod
    def from_csv(cls, path: Path) -> "Universe":
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        required = {"entity", "symbol", "start", "end"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        rows = []
        for rec in df.to_dict("records"):
            ciks = tuple(c.strip() for c in rec.get("cik", "").split(";") if c.strip())
            rows.append(MembershipRow(
                entity=rec["entity"].strip(),
                symbol=rec["symbol"].strip(),
                alpaca_symbol=(rec.get("alpaca_symbol") or rec["symbol"]).strip(),
                ciks=ciks,
                start=pd.Timestamp(rec["start"]),
                end=pd.Timestamp(rec["end"]) if rec["end"].strip() else None,
                notes=rec.get("notes", ""),
            ))
        return cls(rows)

    # ---------- queries ----------

    def entities(self) -> List[str]:
        return sorted(self._by_entity)

    def rows_for(self, entity: str) -> List[MembershipRow]:
        return list(self._by_entity.get(entity, []))

    def is_member(self, entity: str, date: pd.Timestamp) -> bool:
        return any(r.contains(date) for r in self._by_entity.get(entity, ()))

    def members(self, date: pd.Timestamp) -> List[str]:
        date = pd.Timestamp(date)
        return sorted(e for e, rows in self._by_entity.items() if any(r.contains(date) for r in rows))

    def membership_matrix(self, calendar: Iterable[pd.Timestamp]) -> pd.DataFrame:
        """Boolean frame (dates x entities)."""
        cal = pd.DatetimeIndex(calendar)
        out = pd.DataFrame(False, index=cal, columns=self.entities())
        for r in self.rows:
            mask = (cal >= r.start) & ((cal <= r.end) if r.end is not None else True)
            out.loc[mask, r.entity] = True
        return out

    def validate(self, calendar: Iterable[pd.Timestamp], expected: Optional[int] = None) -> List[Tuple[pd.Timestamp, int]]:
        """Sessions whose member count differs from `expected` (empty list = OK)."""
        counts = self.membership_matrix(calendar).sum(axis=1)
        if expected is None:
            return []
        bad = counts[counts != expected]
        return [(d, int(n)) for d, n in bad.items()]

    def alpaca_symbol(self, entity: str) -> str:
        rows = self._by_entity[entity]
        return rows[-1].alpaca_symbol

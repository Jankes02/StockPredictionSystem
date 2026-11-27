"""SQLite journal of every bot run: signals, decisions, orders, fills and equity."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    decision_date TEXT NOT NULL,
    fill_date TEXT NOT NULL,
    started_utc TEXT NOT NULL,
    finished_utc TEXT,
    dry_run INTEGER NOT NULL,
    status TEXT NOT NULL,
    message TEXT,
    selection TEXT
);
CREATE TABLE IF NOT EXISTS signals (
    run_id INTEGER, symbol TEXT, agent TEXT, signal INTEGER, confidence REAL, kind TEXT
);
CREATE TABLE IF NOT EXISTS decisions (
    run_id INTEGER, symbol TEXT, action TEXT, score REAL, filtered INTEGER
);
CREATE TABLE IF NOT EXISTS orders (
    client_order_id TEXT PRIMARY KEY,
    run_id INTEGER,
    decision_date TEXT,
    fill_date TEXT,
    entity TEXT,
    symbol TEXT,
    side TEXT,
    qty INTEGER,
    est_price REAL,
    reason TEXT,
    submitted_utc TEXT,
    broker_order_id TEXT,
    status TEXT,
    filled_qty INTEGER DEFAULT 0,
    filled_avg_price REAL,
    filled_at TEXT
);
CREATE TABLE IF NOT EXISTS equity (
    recorded_utc TEXT, as_of_date TEXT, equity REAL, cash REAL, buying_power REAL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Journal:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # ---------- runs ----------

    def start_run(self, decision_date: str, fill_date: str, dry_run: bool, selection: Dict) -> int:
        cur = self.conn.execute(
            "INSERT INTO runs (decision_date, fill_date, started_utc, dry_run, status, selection) VALUES (?,?,?,?,?,?)",
            (decision_date, fill_date, _now(), int(dry_run), "started", json.dumps(selection, sort_keys=True)),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def finish_run(self, run_id: int, status: str, message: str = "") -> None:
        self.conn.execute("UPDATE runs SET status=?, message=?, finished_utc=? WHERE run_id=?",
                          (status, message, _now(), run_id))
        self.conn.commit()

    def submitted_run_exists(self, decision_date: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM runs WHERE decision_date=? AND dry_run=0 AND status='submitted' LIMIT 1",
            (decision_date,),
        ).fetchone()
        return row is not None

    def runs(self) -> List[dict]:
        cur = self.conn.execute("SELECT * FROM runs ORDER BY run_id")
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    # ---------- signals / decisions ----------

    def log_signals(self, run_id: int, signals: Iterable[dict]) -> None:
        self.conn.executemany(
            "INSERT INTO signals VALUES (?,?,?,?,?,?)",
            [(run_id, s["symbol"], s["agent"], int(s["signal"]), float(s["confidence"]), s["kind"]) for s in signals],
        )
        self.conn.commit()

    def log_decisions(self, run_id: int, decisions: Iterable[dict], filtered: Iterable[dict]) -> None:
        kept = {(d["symbol"], d["action"]) for d in filtered}
        self.conn.executemany(
            "INSERT INTO decisions VALUES (?,?,?,?,?)",
            [(run_id, d["symbol"], d["action"], float(d["score"]), int((d["symbol"], d["action"]) not in kept))
             for d in decisions],
        )
        self.conn.commit()

    # ---------- orders ----------

    def log_order(self, run_id: int, *, client_order_id: str, decision_date: str, fill_date: str,
                  entity: str, symbol: str, side: str, qty: int, est_price: float, reason: str,
                  broker_order_id: str = "", status: str = "planned") -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO orders (client_order_id, run_id, decision_date, fill_date, entity, symbol, side, "
            "qty, est_price, reason, submitted_utc, broker_order_id, status) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (client_order_id, run_id, decision_date, fill_date, entity, symbol, side, int(qty),
             float(est_price) if est_price == est_price else None, reason, _now(), broker_order_id, status),
        )
        self.conn.commit()

    def update_order(self, client_order_id: str, *, status: str, broker_order_id: str = "",
                     filled_qty: int = 0, filled_avg_price: Optional[float] = None,
                     filled_at: Optional[str] = None) -> None:
        self.conn.execute(
            "UPDATE orders SET status=?, broker_order_id=COALESCE(NULLIF(?, ''), broker_order_id), "
            "filled_qty=?, filled_avg_price=?, filled_at=? WHERE client_order_id=?",
            (status, broker_order_id, int(filled_qty), filled_avg_price, filled_at, client_order_id),
        )
        self.conn.commit()

    def pending_order_ids(self, final_statuses: Iterable[str]) -> List[str]:
        finals = tuple(final_statuses)
        marks = ",".join("?" for _ in finals)
        cur = self.conn.execute(
            f"SELECT client_order_id FROM orders WHERE status NOT IN ({marks}) AND status != 'planned'", finals)
        return [r[0] for r in cur.fetchall()]

    def orders(self) -> List[dict]:
        cur = self.conn.execute("SELECT * FROM orders ORDER BY decision_date, side DESC, client_order_id")
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    # ---------- equity ----------

    def log_equity(self, as_of_date: str, equity: float, cash: float, buying_power: float) -> None:
        self.conn.execute("INSERT INTO equity VALUES (?,?,?,?,?)", (_now(), as_of_date, equity, cash, buying_power))
        self.conn.commit()

# Universe membership files

`djia_membership.csv` — point-in-time membership of the Dow Jones Industrial
Average from 2016-01-04 (one row per *entity*, inclusive `start`/`end` trading
dates; empty `end` = still a member).

Columns:
- `entity` — stable id used by the backtester (one company, even across ticker
  changes: e.g. `UTX_RTX`; `DD_OLD` vs `DWDP` are different companies).
- `symbol` — ticker while the entity was a member.
- `alpaca_symbol` — symbol under which Alpaca serves the history.
- `cik` — SEC CIK(s), `;`-separated when a company changed filer (Disney 2019).
- `start` / `end` — first / last session as a member.
- `source` — `wiki` = <https://en.wikipedia.org/wiki/Historical_components_of_the_Dow_Jones_Industrial_Average>
  (revision 1385184581, read 2026-11-26); `spdji-2026-06-23` = S&P Dow Jones
  Indices press release "Alphabet Set to Join and Honeywell International to
  Remain in Dow Jones Industrial Average" (effective prior to the open on
  2026-06-29).

Changes since 2016: 2017-09-01 DWDP for DD; 2018-06-26 WBA for GE;
2019-04-02 DOW for DWDP; 2020-04-06 RTX for UTX (rename, same entity);
2020-08-31 AMGN/CRM/HON for XOM/PFE/RTX; 2024-02-26 AMZN for WBA;
2024-11-08 NVDA/SHW for INTC/DOW; 2026-06-29 GOOGL for VZ.
Every session must have exactly 30 members (checked by `Universe.validate`).
Price-history availability per entity is checked by `scripts/audit_us_data.py`.

`spinoffs.csv` lists corporate actions that the vendor's adjusted series
misses. `scripts/derive_spinoff_adjustments.py` turns them into
`adjustments.csv`, using raw Alpaca prices. `adjustments.csv` is therefore
generated locally and not tracked (Alpaca data may not be redistributed); its
checksum is in `data/MANIFEST.csv`.

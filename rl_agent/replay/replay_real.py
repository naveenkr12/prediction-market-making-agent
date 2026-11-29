"""Replay the frozen strategies on real Kalshi history (Soumya's RL archive).

What it does, per contract:
  * takes the contract's final hour of real minute quotes and real trades;
  * runs the SAME paper-quoting engine and strategies as the live dashboard
    (dashboard/engine.py, dashboard/strategies.py): HJB, fixed spread,
    inventory skew, PPO v2 and RL v3;
  * a strategy's quote fills only when a real trade reaches its price, after
    the queue ahead (50 contracts unless it improves the top of book) and at
    most 10% participation, with a 1 s delay after quoting;
  * settles every remaining YES contract at the contract's real outcome.

Nothing is trained here. No strategy ever saw this archive, so every
contract is out of sample. Prices do not react to our fills (it is history).

Run from the team-repo folder:
  python rl_agent/replay/replay_real.py --data-dir "/path/to/Data_PM_RL/Data" --limit 5   # smoke test
  python rl_agent/replay/replay_real.py --data-dir "/path/to/Data_PM_RL/Data"             # full run
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="Folder that contains dataset/ (…/Data_PM_RL/Data)")
    ap.add_argument("--split", default="all", choices=["all", "train", "validation", "test"])
    ap.add_argument("--decision-seconds", type=int, default=300, choices=[60, 300])
    ap.add_argument("--limit", type=int, default=0, help="Only the first N contracts (smoke test)")
    ap.add_argument("--out", default=None, help="Output folder (default rl_agent/replay/results/<split>_<secs>s)")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--extra-model", default=None, help="also run this v3-style model (e.g. the real-data fine-tune)")
    ap.add_argument("--extra-name", default="v3real")
    return ap.parse_args()


ARGS = parse_args()
os.environ["PM_RL_DATA_DIR"] = ARGS.data_dir
for p in (ROOT, ROOT / "data_pipeline"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import rl_loader as L  # noqa: E402  (Soumya's loader; reads PM_RL_DATA_DIR)
from dashboard import config  # noqa: E402
from dashboard.engine import Engine  # noqa: E402
from dashboard.strategies import V3Agent, build  # noqa: E402
from simulator.execution import BookSnapshot  # noqa: E402

config.EPISODE_S = 3600          # final hour, as in training and the dashboard
HOUR = 3600


class NoFeed:
    """The engine never polls in replay; we push books and trades ourselves."""
    request_count = 0
    errors = 0


def iso(x):
    return pd.Timestamp(x).tz_convert("UTC").isoformat() if pd.Timestamp(x).tzinfo else pd.Timestamp(x, tz="UTC").isoformat()


def run_contract(meta: pd.Series, bars: pd.DataFrame, trades: pd.DataFrame, strategies, decision_s: int):
    close_ts = pd.Timestamp(meta.episode_end_utc).timestamp()
    start_ts = close_ts - HOUR
    m = {"ticker": meta.market_id, "title": meta.title, "yes_sub_title": meta.get("yes_sub_title", ""),
         "series_ticker": meta.series_ticker, "event_ticker": meta.event_ticker,
         "open_time": iso(meta.open_time), "close_time": iso(meta.episode_end_utc)}

    engine = Engine(NoFeed(), strategies, decision_s=decision_s)
    engine.add_market(m, now=start_ts)
    ms = engine.markets[meta.market_id]
    ms.trades = deque(maxlen=200000)    # keep every trade in the decision window

    bars = bars.sort_values("bar_start_ts")
    hour = bars[bars.bar_start_ts >= start_ts - 1e-6]
    prev = bars[bars.bar_start_ts < start_ts - 1e-6].tail(1)   # quote known at the start of the hour
    tr = trades[(trades.ts >= start_ts) & (trades.ts < close_ts)].sort_values("ts")
    tr_ts = tr.ts.to_numpy()

    def set_book(row, now):
        ok = bool(row.get("two_sided", False)) and np.isfinite(row.yes_bid) and np.isfinite(row.yes_ask)
        if ok:
            try:
                ms.book = BookSnapshot(float(row.yes_bid), float(row.yes_ask))
                ms.healthy = True
                ms.last_mark = (ms.book.bid + ms.book.ask) / 2
            except ValueError:
                ok = False
        if not ok:
            ms.healthy = False
            for name in ms.strategies:
                engine._cancel_all(ms, name, now, "book one-sided")
        ms.book_ts = now

    last_row = prev.iloc[0] if len(prev) else None
    minute_starts = start_ts + 60.0 * np.arange(60)
    for k, t0 in enumerate(minute_starts):
        if last_row is not None:                       # book = latest completed minute quote
            set_book(last_row, t0)
        if (k * 60) % decision_s == 0:
            engine.decide(ms, t0)
        lo, hi = np.searchsorted(tr_ts, t0, "left"), np.searchsorted(tr_ts, t0 + 60, "left")
        if hi > lo:
            chunk = tr.iloc[lo:hi]
            engine.process_trades(ms.ticker, [
                {"trade_id": r.trade_id, "ts": float(r.ts), "yes_price_dollars": str(r.price),
                 "count_fp": str(r.quantity), "taker_outcome_side": "yes" if r.sign > 0 else "no",
                 "is_block_trade": False} for r in chunk.itertuples()])
        this = hour[(hour.bar_start_ts >= t0 - 1e-6) & (hour.bar_start_ts < t0 + 60 - 1e-6)]
        if len(this):
            last_row = this.iloc[0]

    mark = ms.last_mark
    marked = {n: (float(ss.account.equity(mark)) - config.INITIAL_CASH) if mark is not None else np.nan
              for n, ss in ms.strategies.items()}
    pre_settle_q = {n: float(ss.account.inventory) for n, ss in ms.strategies.items()}
    engine.update_status(ms.ticker, {"status": "finalized", "result": "yes" if int(meta.y_outcome) == 1 else "no"},
                         close_ts)

    rows = []
    for s in strategies:
        if not s.available:
            continue
        ss = ms.strategies[s.name]
        inv = [f["inventory"] for f in ss.fills]
        rows.append({"market_id": meta.market_id, "category": meta.category, "split": meta.split,
                     "outcome": int(meta.y_outcome), "strategy": s.name,
                     "pnl": float(ss.account.cash) - config.INITIAL_CASH,
                     "pnl_marked": marked[s.name],
                     "fills": len(ss.fills), "contracts_filled": float(sum(f["qty"] for f in ss.fills)),
                     "fees": float(ss.account.total_fees), "final_inventory": pre_settle_q[s.name],
                     "max_abs_inventory": float(max([abs(x) for x in inv], default=0.0)),
                     "trades_in_hour": int(len(tr)), "median_spread": float(meta.median_spread)})
    return rows


def boot_mean(x, n, rng):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan, np.nan
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(axis=1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(df: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    out = []
    groups = [("All", df)] + [(c, g) for c, g in df.groupby("category")]
    for name, g in groups:
        wide = g.pivot(index="market_id", columns="strategy", values="pnl")
        wide_m = g.pivot(index="market_id", columns="strategy", values="pnl_marked")
        fills = g.pivot(index="market_id", columns="strategy", values="fills")
        for s in wide.columns:
            mean, lo, hi = boot_mean(wide[s], n_boot, rng)
            mm, mlo, mhi = boot_mean(wide_m[s], n_boot, rng)
            row = {"group": name, "strategy": s, "contracts": int(wide[s].notna().sum()),
                   "mean_pnl": mean, "pnl_lo": lo, "pnl_hi": hi,
                   "mean_pnl_marked": mm, "marked_lo": mlo, "marked_hi": mhi,
                   "worst5_avg_loss": float(-np.sort(wide[s].dropna())[:max(1, len(wide[s].dropna()) // 20)].mean()),
                   "mean_fills": float(fills[s].mean())}
            if "hjb" in wide.columns and s != "hjb":
                d, dlo, dhi = boot_mean(wide[s] - wide["hjb"], n_boot, rng)
                dm, dmlo, dmhi = boot_mean(wide_m[s] - wide_m["hjb"], n_boot, rng)
                row.update({"minus_hjb": d, "minus_hjb_lo": dlo, "minus_hjb_hi": dhi,
                            "minus_hjb_marked": dm, "minus_hjb_marked_lo": dmlo, "minus_hjb_marked_hi": dmhi})
            out.append(row)
    return pd.DataFrame(out)


def main():
    t_start = time.time()
    c = L.contracts(venue="kalshi")
    if ARGS.split != "all":
        c = c[c.split == ARGS.split]
    c = c.sort_values(["category", "market_id"]).reset_index(drop=True)
    if ARGS.limit:
        c = c.groupby("category").head(max(1, ARGS.limit // max(1, c.category.nunique()))).head(ARGS.limit)
    print(f"{len(c)} Kalshi contracts ({ARGS.split}), decisions every {ARGS.decision_seconds}s")

    all_bars = L.bars()
    all_bars = all_bars[all_bars.market_id.isin(set(c.market_id))]
    bars_by = dict(tuple(all_bars.groupby("market_id")))

    strategies = build(include_ppo=True, decision_s=ARGS.decision_seconds)
    if ARGS.extra_model:
        extra = V3Agent(Path(ARGS.extra_model))
        extra.name, extra.label = ARGS.extra_name, ARGS.extra_name
        strategies.append(extra)
    for s in strategies:
        print(f"  {s.name:6s} {'ready' if s.available else 'SKIPPED: ' + s.reason}")

    rows, failed = [], []
    for i, meta in enumerate(c.itertuples(index=False)):
        meta = pd.Series(meta._asdict())
        try:
            tr = L.trades(meta.market_id, "kalshi")
            rows += run_contract(meta, bars_by[meta.market_id], tr, strategies, ARGS.decision_seconds)
        except Exception as exc:   # one bad contract must not stop the run
            failed.append((meta.market_id, repr(exc)))
        if (i + 1) % 50 == 0 or i + 1 == len(c):
            print(f"  {i + 1}/{len(c)} contracts done ({time.time() - t_start:.0f}s)")

    out = Path(ARGS.out) if ARGS.out else ROOT / "rl_agent" / "replay" / "results" / (f"{ARGS.split}_{ARGS.decision_seconds}s" + (f"_{ARGS.extra_name}" if ARGS.extra_model else ""))
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_contract.csv", index=False)
    if failed:
        pd.DataFrame(failed, columns=["market_id", "error"]).to_csv(out / "failed.csv", index=False)
        print(f"{len(failed)} contracts failed; first: {failed[0]}")
    if df.empty:
        print("No results.")
        return
    summ = summarize(df, ARGS.boot)
    summ.to_csv(out / "summary.csv", index=False)

    pd.set_option("display.width", 200)
    show = summ[["group", "strategy", "contracts", "mean_pnl", "pnl_lo", "pnl_hi", "mean_pnl_marked",
                 "worst5_avg_loss", "mean_fills", "minus_hjb", "minus_hjb_lo", "minus_hjb_hi"]].round(3)
    print("\nDollars per contract-hour (real prices, simulated fills). minus_hjb = strategy - HJB, paired.")
    print(show.to_string(index=False))
    print(f"\nSaved to {out}  ({time.time() - t_start:.0f}s)")


if __name__ == "__main__":
    main()

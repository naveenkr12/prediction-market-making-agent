"""Fine-tune RL v3 on real Kalshi history (Soumya's archive), then pick the
best checkpoint on validation contracts.

Each training episode is one real contract's final hour:
  * real minute quotes are the book; real trades decide fills, using the same
    dashboard/engine.py rules as the replay test (queue ahead, 10%
    participation, 1 s delay, maker fees);
  * reward = change in marked wealth (cash + inventory x mid) each decision,
    with the contract's REAL outcome at the end, minus v3's own risk penalty
    (which also charges inventory still held at the close);
  * YES/NO mirroring doubles the data (as in v3's original training).

Only the train split is used for learning and only the validation split for
choosing the checkpoint. The test split stays untouched for replay_real.py.

Run from the team-repo folder:
  python rl_agent/replay/train_real.py --data-dir "/path/to/Data_PM_RL/Data" --timesteps 3000 --eval-every 1000   # smoke test
  python rl_agent/replay/train_real.py --data-dir "/path/to/Data_PM_RL/Data"                                       # full run
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--decision-seconds", type=int, default=300, choices=[60, 300])
    ap.add_argument("--resume", default=None, help="model to start from (default: the matching v3 model)")
    ap.add_argument("--timesteps", type=int, default=300_000)
    ap.add_argument("--eval-every", type=int, default=25_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--risk-lambda", type=float, default=0.002)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None, help="default rl_agent/v3/models/ppo_v3_real[_60s]")
    return ap.parse_args()


ARGS = parse_args()
os.environ["PM_RL_DATA_DIR"] = ARGS.data_dir
for p in (ROOT, ROOT / "data_pipeline"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from gymnasium import spaces  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize  # noqa: E402

from dashboard import config  # noqa: E402
from dashboard.engine import Engine  # noqa: E402
from rl_agent.v3.env_v3 import SIGMA_REF  # noqa: E402
from rl_agent.v3.features import OBS_DIM, FeatureTracker, decode_action  # noqa: E402
from simulator.execution import BookSnapshot  # noqa: E402
from simulator.hjb_policy import executable_action  # noqa: E402

HOUR = 3600


# ----------------------------------------------------------------- data
def load_episodes(split: str) -> list[dict]:
    """One dict per Kalshi contract: 60 minute books + trades, as numpy arrays."""
    cache = ROOT / "rl_agent" / "replay" / f"cache_{split}.pkl"
    if cache.exists():
        with open(cache, "rb") as f:
            return pickle.load(f)
    import rl_loader as L
    c = L.contracts(venue="kalshi", split=split).sort_values("market_id").reset_index(drop=True)
    bars = L.bars()
    bars = bars[bars.market_id.isin(set(c.market_id))]
    by = dict(tuple(bars.groupby("market_id")))
    eps = []
    for meta in c.itertuples(index=False):
        close = pd.Timestamp(meta.episode_end_utc).timestamp()
        start = close - HOUR
        b = by.get(meta.market_id)
        if b is None:
            continue
        b = b.sort_values("bar_start_ts")
        books = np.full((60, 2), np.nan)          # book in force at the start of each minute
        last = b[b.bar_start_ts < start - 1e-6].tail(1)
        prev = last.iloc[0] if len(last) else None
        for k in range(60):
            t0 = start + 60 * k
            if prev is not None and bool(prev.get("two_sided", False)):
                books[k] = (prev.yes_bid, prev.yes_ask)
            this = b[(b.bar_start_ts >= t0 - 1e-6) & (b.bar_start_ts < t0 + 60 - 1e-6)]
            if len(this):
                prev = this.iloc[0]
        tr = L.trades(meta.market_id, "kalshi")
        tr = tr[(tr.ts >= start) & (tr.ts < close)].sort_values("ts")
        if not np.isfinite(books).all(axis=1).any():
            continue
        eps.append({"market_id": meta.market_id, "category": meta.category, "outcome": int(meta.y_outcome),
                    "open_time": pd.Timestamp(meta.open_time).isoformat(), "start": start, "close": close,
                    "books": books, "ts": tr.ts.to_numpy(float), "price": tr.price.to_numpy(float),
                    "qty": tr.quantity.to_numpy(float), "sign": tr.sign.to_numpy(int),
                    "tid": tr.trade_id.astype(str).to_numpy()})
    with open(cache, "wb") as f:
        pickle.dump(eps, f)
    return eps


# ----------------------------------------------------------------- env
class _NoSeen:
    """Trade ids are unique in the archive; skip the engine's slow linear duplicate check."""
    def __contains__(self, x):
        return False

    def append(self, x):
        pass


class _Agent:
    name, label, available, reason = "agent", "RL v3 (real)", True, ""


class RealReplayEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, episodes, decision_seconds=300, risk_lambda=0.002, mirror=True, seed=0, sequential=False):
        super().__init__()
        self.episodes, self.ds, self.lam = episodes, decision_seconds, risk_lambda
        self.mirror, self.sequential, self.next_idx = mirror, sequential, 0
        self.m = decision_seconds // 60
        self.rng = np.random.default_rng(seed)
        self.observation_space = spaces.Box(-3, 3, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Box(-1, 1, shape=(4,), dtype=np.float32)

    # --- helpers
    def _set_book(self, k):
        bid, ask = self.books[k]
        ok = np.isfinite(bid) and np.isfinite(ask)
        if ok:
            try:
                self.ms.book = BookSnapshot(float(bid), float(ask))
                self.ms.healthy, self.ms.last_mark = True, (bid + ask) / 2
                self.last_ba = (float(bid), float(ask))
            except ValueError:
                ok = False
        if not ok:
            self.ms.healthy = False
            self.engine._cancel_all(self.ms, "agent", self.start + 60 * k, "book one-sided")
        self.ms.book_ts = self.start + 60 * k

    def _run_minute(self, k):
        lo, hi = self.cuts[k], self.cuts[k + 1]
        if hi > lo:
            e, f = self.ep, self.flip
            sl = slice(lo, hi)
            price = 1 - e["price"][sl] if f else e["price"][sl]
            sign = -e["sign"][sl] if f else e["sign"][sl]
            self.engine.process_trades(self.ms.ticker, [
                {"trade_id": t, "ts": float(ts), "yes_price_dollars": f"{p:.4f}", "count_fp": f"{q:.2f}",
                 "taker_outcome_side": "yes" if s > 0 else "no", "is_block_trade": False}
                for t, ts, p, q, s in zip(e["tid"][sl], e["ts"][sl], price, e["qty"][sl], sign)])
            self.win_signs.extend(sign.tolist())
            self.win_qty.extend(e["qty"][sl].tolist())

    def _equity(self):
        a = self.ms.strategies["agent"].account
        return float(a.cash) + float(a.inventory) * (self.ms.last_mark if self.ms.last_mark is not None else 0.5)

    def _obs(self):
        bid, ask = self.last_ba
        inv = float(self.ms.strategies["agent"].account.inventory)
        return self.tracker.observe(bid, ask, inv, self.k * 60 / HOUR)

    # --- gym API
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if self.sequential:
            self.ep = self.episodes[self.next_idx % len(self.episodes)]
            self.next_idx += 1
        else:
            self.ep = self.episodes[int(self.rng.integers(len(self.episodes)))]
        self.flip = bool(self.mirror and self.rng.random() < 0.5)
        e = self.ep
        self.books = (1 - e["books"][:, ::-1]) if self.flip else e["books"]
        self.outcome = 1 - e["outcome"] if self.flip else e["outcome"]
        self.start = e["start"]
        self.cuts = np.searchsorted(e["ts"], self.start + 60 * np.arange(61), "left")
        meta = {"ticker": e["market_id"], "title": "", "series_ticker": "", "event_ticker": "",
                "open_time": e["open_time"], "close_time": pd.Timestamp(e["close"], unit="s", tz="UTC").isoformat()}
        self.engine = Engine(type("F", (), {"request_count": 0, "errors": 0})(), [_Agent()], decision_s=self.ds)
        self.engine.add_market(meta, now=self.start)
        self.ms = self.engine.markets[e["market_id"]]
        self.ms.seen_ids = _NoSeen()
        self.tracker, self.k, self.win_signs, self.win_qty = FeatureTracker(), 0, [], []
        first = int(np.argmax(np.isfinite(self.books).all(axis=1)))
        self.last_ba = tuple(float(x) for x in self.books[first])
        self._set_book(0)
        return self._obs(), {}

    def step(self, action):
        t0 = self.start + 60 * self.k
        ss = self.ms.strategies["agent"]
        inv = float(ss.account.inventory)
        if self.ms.healthy:
            mid = 0.5 * (self.ms.book.bid + self.ms.book.ask)
            bid, ask, bs, as_ = decode_action(action, mid, inv, config.INVENTORY_LIMIT)
            qa, _ = executable_action(bid, ask, bs, as_, {"bid": self.ms.book.bid, "ask": self.ms.book.ask},
                                      tick="0.01", lot="0.01")
            self.engine.place(self.ms, "agent", qa, t0)
        eq0, q0 = self._equity(), inv
        self.win_signs, self.win_qty = [], []
        for j in range(self.k, self.k + self.m):
            if j > self.k:
                self._set_book(j)
            self._run_minute(j)
        self.k += self.m
        done = self.k >= 60
        p = self.ms.last_mark if self.ms.last_mark is not None else 0.5
        pq = p * (1 - p)
        if done:
            q_end = float(ss.account.inventory)
            self.engine.update_status(self.ms.ticker, {"status": "finalized",
                                                       "result": "yes" if self.outcome == 1 else "no"}, t0 + self.ds)
            eq1 = float(ss.account.cash)
            var = q_end ** 2 * pq
        else:
            self._set_book(self.k)
            eq1 = self._equity()
            q1 = float(ss.account.inventory)
            var = q1 ** 2 * pq ** 2 * SIGMA_REF ** 2 * self.ds
        reward = (eq1 - eq0) - 0.5 * self.lam * var
        self.tracker.record_window(self.win_signs, self.win_qty)
        info = {"pnl": float(ss.account.cash) - config.INITIAL_CASH if done else None, "fills": len(ss.fills)}
        return self._obs(), float(reward), done, False, info


# ----------------------------------------------------------------- training
def evaluate(model, episodes, ds):
    env = RealReplayEnv(episodes, ds, mirror=False, sequential=True)
    pnls = []
    for _ in range(len(episodes)):
        obs, _ = env.reset()
        done = False
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, _, done, _, info = env.step(a)
        pnls.append(info["pnl"])
    x = np.asarray(pnls)
    return float(x.mean()), float(np.sort(x)[:max(1, len(x) // 20)].mean())


def main():
    t0 = time.time()
    torch.set_num_threads(1)
    ds = ARGS.decision_seconds
    base = ROOT / "rl_agent" / "v3" / "models" / ("ppo_v3_60s.zip" if ds == 60 else "ppo_v3.zip")
    start_model = Path(ARGS.resume) if ARGS.resume else base
    out = Path(ARGS.out) if ARGS.out else ROOT / "rl_agent" / "v3" / "models" / ("ppo_v3_real_60s" if ds == 60 else "ppo_v3_real")

    print("loading real episodes (first run builds a cache, ~1-2 min)...", flush=True)
    train, val = load_episodes("train"), load_episodes("validation")
    print(f"  {len(train)} train contracts, {len(val)} validation contracts ({time.time()-t0:.0f}s)", flush=True)

    fns = [lambda i=i: RealReplayEnv(train, ds, ARGS.risk_lambda, mirror=True, seed=ARGS.seed * 1000 + i)
           for i in range(ARGS.n_envs)]
    venv = VecNormalize(VecMonitor(DummyVecEnv(fns)), norm_obs=False, norm_reward=True, gamma=1.0, clip_reward=20.0)
    model = PPO.load(str(start_model), env=venv, device="cpu",
                     custom_objects={"learning_rate": ARGS.lr, "ent_coef": 0.003, "n_steps": 512, "batch_size": 1024})

    best_mean, best_tail = evaluate(model, val, ds)
    print(f"start model {start_model.name}: validation mean PnL {best_mean:+.3f}/h, worst-5% avg {best_tail:+.2f}", flush=True)
    model.save(str(out) + "_best")          # if nothing beats the start model, 'best' is the start model
    best_step, base_steps = 0, model.num_timesteps
    target = model.num_timesteps + ARGS.timesteps
    while model.num_timesteps < target:
        model.learn(total_timesteps=min(ARGS.eval_every, target - model.num_timesteps), reset_num_timesteps=False)
        mean, tail = evaluate(model, val, ds)
        tag = ""
        if mean > best_mean:
            best_mean, best_tail, best_step, tag = mean, tail, model.num_timesteps - base_steps, "  <- best so far, saved"
            model.save(str(out) + "_best")
        print(f"{model.num_timesteps - base_steps:>9,} steps {time.time()-t0:6.0f}s  validation mean {mean:+.3f}/h, "
              f"worst-5% avg {tail:+.2f}{tag}", flush=True)
    model.save(str(out) + "_last")
    print(f"\nbest checkpoint at {best_step:,} steps (0 = start model): {out}_best.zip  "
          f"[validation mean {best_mean:+.3f}/h]  total {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

"""E9: do the simulator results hold in calm markets as well as volatile ones?

Splits the test markets of exp_sim into terciles of volatility and into US-hours vs off-hours, and recomputes
the 60 s markout per contract of selected policies in each bucket (bootstrap CIs over markets).

Volatility per market: the trailing 15-min Binance realised vol at the market's open (panel column `sig`, known
before the market trades, so a live maker could condition on it). If the panel is not on disk the script falls
back to the realised settlement move |log(A_true / K)| from results/settlement_level.parquet, which is ex post.
Reads results/sim_per_market_*.parquet, so it needs no raw data. Writes results/exp_regime.json.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
POLICIES = ("baseline", "random_0.3", "rule_vol_0.3", "gbm_kalshi_0.3", "gbm_spot_0.3", "oracle")
GRID = [(q, l) for q in (0, 2000, 10000) for l in (0.1, 0.5, 1.0)]
B = 2000


def market_vol():
    p = ROOT / "data" / "panel_lag0.parquet"
    if p.exists():
        d = pd.read_parquet(p, columns=["ticker", "k", "sig"])
        return d[d.k == 0].set_index("ticker").sig.rename("vol"), "binance_15m_vol_at_open"
    s = pd.read_parquet(OUT / "settlement_level.parquet").set_index("ticker")
    return np.log(s.A_true / s.K).abs().rename("vol"), "abs_settlement_move"


def close_hour_et(ticker):
    return int(ticker.split("-")[1][-4:-2])  # KXBTC15M-26DEC081915-15 closes 19:15 US/Eastern


def per_contract(per, pol, idx):
    m, q = per[f"{pol}_mko"].to_numpy(), per[f"{pol}_q"].to_numpy()
    bs = m[idx].sum(1) / np.maximum(q[idx].sum(1), 1) * 100
    return float(m.sum() / max(q.sum(), 1) * 100), bs


def summarise(per, rng):
    idx = rng.integers(0, len(per), (B, len(per)))
    out = {"n_markets": int(len(per))}
    base, base_bs = per_contract(per, "baseline", idx)
    for pol in POLICIES:
        if f"{pol}_mko" not in per: continue
        v, bs = per_contract(per, pol, idx)
        out[pol] = {"mko_c": v, "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                    "contracts": float(per[f"{pol}_q"].sum())}
        if pol != "baseline":
            out[pol]["vs_baseline_ci"] = [float(np.percentile(bs - base_bs, 2.5)), float(np.percentile(bs - base_bs, 97.5))]
    return out


def main():
    vol, vol_name = market_vol()
    rng = np.random.default_rng(0)
    res = {"vol_measure": vol_name, "configs": {}}
    for q, l in GRID:
        per = pd.read_parquet(OUT / f"sim_per_market_q{q}_l{l}.parquet").join(vol, on="ticker").dropna(subset=["vol"])
        per["hour"] = per.ticker.map(close_hour_et)
        lo, hi = per.vol.quantile([1 / 3, 2 / 3])
        buckets = {"calm": per[per.vol <= lo], "middle": per[(per.vol > lo) & (per.vol <= hi)], "volatile": per[per.vol > hi],
                   "us_hours_9_17_et": per[(per.hour >= 9) & (per.hour < 17)],
                   "off_hours": per[(per.hour < 9) | (per.hour >= 17)]}
        res["configs"][f"q{q}_l{l}"] = {"vol_tercile_cuts": [float(lo), float(hi)],
                                       **{name: summarise(g, rng) for name, g in buckets.items()}}
    json.dump(res, open(OUT / "exp_regime.json", "w"), indent=1)
    print("volatility measure:", vol_name)
    for cfg in ("q0_l0.1", "q2000_l0.5"):
        print(f"\n{cfg}  (cents per contract, 60 s markout)")
        for b in ("calm", "middle", "volatile", "us_hours_9_17_et", "off_hours"):
            r = res["configs"][cfg][b]
            cells = "  ".join(f"{p}={r[p]['mko_c']:+.2f} [{r[p]['ci'][0]:+.2f},{r[p]['ci'][1]:+.2f}]" for p in ("baseline", "rule_vol_0.3", "gbm_spot_0.3", "oracle") if p in r)
            print(f"  {b:17s} n={r['n_markets']:3d}  {cells}")


if __name__ == "__main__":
    main()

"""Market-structure analyses on the per-second panel and raw tapes.

M1  Calibration: Brier score of the Kalshi mid vs the spot-implied FV vs their average at fixed minutes.
M2  Lead-lag: correlation of 1 s Binance returns at lag L with 1 s Kalshi mid changes (L>0 = spot leads).
    Also: share of a spot move's eventual Kalshi response that has arrived after L seconds (impulse response
    by regression of Kalshi mid change over (t, t+L] on spot FV change over (t-1, t]).
M3  Real makers' markout: maker side of every real trade (1c-tick zone), contract-weighted, at 0-120 s.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from panel import ROOT, RAW

OUT = Path(__file__).resolve().parents[1] / "results"


def main():
    d = pd.read_parquet(ROOT / "panel_lag0.parquet")
    res = {}
    # M1
    first = d.groupby("ticker").first(); res["M1_n_markets"] = len(first)
    for mins_left in (10, 5, 3, 1):
        s = d[d.tau == 60 * mins_left].dropna(subset=["mid"])
        y = s.yes
        bk, bf = ((s.mid - y) ** 2).mean(), ((s.fv - y) ** 2).mean(); bb = (((s.mid + s.fv) / 2 - y) ** 2).mean()
        res[f"M1_brier_{mins_left}m_left"] = {"kalshi_mid": float(bk), "spot_fv": float(bf), "average": float(bb), "n": int(len(s))}
    # M2 lead-lag on 1 s changes, 1c-tick zone
    z = d[(d.mid > 0.1) & (d.mid < 0.9) & (d.tau > 60)].copy()
    g = d.groupby("ticker", sort=False)
    d["dmid1"] = g.mid.diff(); d["dfv1"] = g.fv.diff()
    cc = {}
    for L in range(-5, 16):
        x = d.groupby("ticker", sort=False).dfv1.shift(L)  # spot-FV change L seconds earlier
        m = d.index.isin(z.index) & x.notna() & d.dmid1.notna()
        cc[L] = float(np.corrcoef(x[m], d.dmid1[m])[0, 1])
    res["M2_corr_dmid_vs_dfv_lagged"] = cc
    # impulse response: beta of cumulative Kalshi change over (t, t+L] on FV change over (t-1, t]
    ir = {}
    for L in (1, 2, 3, 5, 10, 30, 60):
        fwd = g.mid.shift(-L) - d.mid
        m = d.index.isin(z.index) & fwd.notna() & d.dfv1.notna()
        x, y = d.dfv1[m].to_numpy(), fwd[m].to_numpy()
        ir[L] = float((x * y).sum() / (x * x).sum())
    res["M2_impulse_beta"] = ir
    # M3 maker markouts over every real trade (proxy mid at second boundaries)
    mids = d.set_index(["ticker", "k"]).mid
    mk = pd.read_parquet(RAW / "markets.parquet").set_index("ticker")
    tot = {h: 0.0 for h in (0, 1, 5, 15, 30, 60, 120)}; wsum = 0.0; per = []
    for tk in d.ticker.unique():
        tr = pd.read_parquet(RAW / "kalshi_trades" / f"{tk}.parquet")
        o = (mk.loc[tk, "open_time"] - pd.Timestamp(0, tz="UTC")).total_seconds()
        t = (tr.ts - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy() - o
        keep = (t >= 0) & (t < 900) & (tr.price.to_numpy() >= 0.10) & (tr.price.to_numpy() <= 0.90)
        tr = tr[keep]; k0 = np.floor(t[keep]).astype(int) + 1
        mm = mids.loc[tk].reindex(range(0, 1100)).to_numpy()
        side = np.where(tr.taker_yes, -1.0, 1.0)  # maker sold YES when the taker bought
        w = tr["size"].to_numpy(); px = tr.price.to_numpy()
        rec = {"ticker": tk, "w": w.sum()}
        for h in tot:
            kk = np.minimum(k0 + h, 899); m_ = mm[kk]
            if h == 0: m_ = mm[np.maximum(k0 - 1, 0)]  # mid just before the trade
            v = side * (m_ - px) * w; v = np.nan_to_num(v)
            tot[h] += v.sum(); rec[h] = v.sum()
        wsum += w.sum(); per.append(rec)
    per = pd.DataFrame(per); rng = np.random.default_rng(0); idx = rng.integers(0, len(per), (2000, len(per)))
    res["M3_maker_markout_c"] = {}
    for h in tot:
        bs = per[h].to_numpy()[idx].sum(1) / per.w.to_numpy()[idx].sum(1) * 100
        res["M3_maker_markout_c"][h] = [float(tot[h] / wsum * 100), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    res["M3_trades_contracts"] = float(wsum)
    json.dump(res, open(OUT / "exp_market.json", "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

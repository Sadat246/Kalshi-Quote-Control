"""E6/E7: millisecond lead-lag and spot-triggered quote protection.

For each market a 50 ms grid holds the Kalshi top-of-book proxy (event-level) and, for each spot venue
(Coinbase BTC-USD, Binance BTCUSDT spot, Binance BTCUSDT perpetual), the last trade price, converted to a
spot-implied fair value (panel.fair_value, basis fixed at open).

E6 (event study): a 'jump' is a fair-value change of >= 1c within 250 ms (declustered: >= 1 s apart; 1c-tick
zone; > 60 s to close). We average the Kalshi mid change in the jump direction from -0.5 s to +5 s.
E7 (quote protection): the maker of exp_sim joins best bid/ask; when a venue's FV rises >= theta within 250 ms
it pulls the ask for C = 1 s (falls: the bid), with order latency L. Controls: no-cancel baseline, and a random
policy that triggers the same number of pulls per side at random times. Swept over venue x theta x L x queue.
Thresholds are chosen on train dates and reported on test dates (same split as exp_models).
"""
import json, sys, glob, zipfile, io
from pathlib import Path
import numpy as np, pandas as pd
from panel import ROOT, RAW, fair_value, load_binance
from sim import run_market

OUT = Path(__file__).resolve().parents[1] / "results"
DT = 0.05; T = int(900 / DT); W = int(0.25 / DT); C = int(1.0 / DT); MK = int(60 / DT)
import os
VENUES = tuple(os.environ.get("VENUES", "coinbase,binance_spot,binance_perp").split(","))
EP = pd.Timestamp(0, tz="UTC")


def load_venue(name):
    p = ROOT / f"venue_{name}.npz"
    if p.exists():
        z = np.load(p); return z["t"], z["p"]
    ts, px = [], []
    if name == "coinbase":
        for f in sorted((RAW / "coinbase").glob("chunk_*.parquet")):
            d = pd.read_parquet(f, columns=["ts", "price"])
            ts.append((d.ts - EP).dt.total_seconds().to_numpy()); px.append(d.price.to_numpy())
    else:
        pre = "spot" if name == "binance_spot" else "perp"
        for f in sorted((RAW / "binance_agg").glob(f"{pre}-*.zip")):
            with zipfile.ZipFile(f) as zf:
                raw = zf.read(zf.namelist()[0])
            d = pd.read_csv(io.BytesIO(raw), header=None if pre == "spot" else 0, usecols=[1, 5])
            d.columns = ["price", "time"]
            div = 1e6 if pre == "spot" else 1e3
            ts.append(d.time.to_numpy() / div); px.append(d.price.to_numpy())
    t = np.concatenate(ts); pr = np.concatenate(px); o = np.argsort(t, kind="stable")
    np.savez(p, t=t[o], p=pr[o]); return t[o], pr[o]


def kalshi_grid(tk, o):
    tr = pd.read_parquet(RAW / "kalshi_trades" / f"{tk}.parquet")
    t = (tr.ts - EP).dt.total_seconds().to_numpy() - o
    keep = (t >= 0) & (t < 900); tr = tr[keep]; t = t[keep]
    k = np.minimum(np.ceil(t / DT).astype(int), T - 1)
    px = tr.price.to_numpy(); ty = tr.taker_yes.to_numpy()
    ask = pd.Series(np.where(ty, px, np.nan)).groupby(k).last().reindex(range(T)).ffill().to_numpy()
    bid = pd.Series(np.where(~ty, px, np.nan)).groupby(k).last().reindex(range(T)).ffill().to_numpy()
    cr = bid >= ask; bid = np.where(cr, ask - 0.01, bid)
    trades = {"t": t, "p": px, "s": tr["size"].to_numpy(), "y": ty}
    return bid, ask, (bid + ask) / 2, trades


def venue_fv(vt, vp, o, K, sig):
    g = o + np.arange(T) * DT
    i = np.searchsorted(vt, g, side="right") - 1
    S = np.where(i >= 0, vp[np.maximum(i, 0)], np.nan)
    pre_t = o - 60 + np.arange(60) + 1.0
    j = np.searchsorted(vt, pre_t, side="right") - 1
    basis = K - np.nanmean(vp[np.maximum(j, 0)])
    S = S + basis
    tau = 900 - np.arange(T) * DT
    win = tau <= 60
    A = np.where(win, pd.Series(np.where(win, S, np.nan)).expanding().mean().to_numpy(), S)
    return fair_value(S, K, tau, np.full(T, sig), np.nan_to_num(A, nan=np.nanmean(S))), tau


def pulls_from_trigger(trig):
    """Boolean pull mask: True for C steps starting at each trigger step."""
    c = np.convolve(trig.astype(float), np.ones(C), mode="full")[:T]
    return c > 0


def main(sel=None):
    mk = pd.read_parquet(RAW / "markets.parquet")
    with open(OUT / "exp_models.json") as f: split = json.load(f)["split"]
    have = {p.stem for p in (RAW / "kalshi_trades").glob("*.parquet")}
    ven = {v: load_venue(v) for v in VENUES}
    lo = max(ven[v][0][0] for v in VENUES) + 120; hi = min(ven[v][0][-1] for v in VENUES)
    mk["o"] = (mk.open_time - EP).dt.total_seconds(); mk["date"] = mk.open_time.dt.strftime("%Y-%m-%d")
    mk = mk[mk.ticker.isin(have) & (mk.o > lo) & (mk.o + 900 < hi)]
    b1 = load_binance(); sig_all = np.log(b1.close).diff().rolling(900, min_periods=300).std()
    rng = np.random.default_rng(0)
    H = [-0.5, -0.25, -0.1, 0, 0.05, 0.1, 0.25, 0.5, 1, 2, 5]
    ev = {v: {h: [] for h in H} for v in VENUES}; ev_size = {v: [] for v in VENUES}; ev_date = {v: [] for v in VENUES}
    THETAS = (0.005, 0.01, 0.02); LATS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0); QS = (0.0, 2000.0)
    rows = []
    for r in mk.itertuples():
        o = r.o; sig = float(sig_all.reindex([int(o)]).iloc[0]) if np.isfinite(sig_all.reindex([int(o)]).iloc[0]) else 3e-5
        bid, ask, mid, trades = kalshi_grid(r.ticker, o)
        if np.isnan(mid).all(): continue
        yes = float(r.result == "yes")
        zone = (mid >= 0.1) & (mid <= 0.9) & (np.arange(T) * DT <= 870)
        zn = np.nan_to_num(zone, nan=False).astype(bool)
        base_args = (trades["t"], trades["p"], trades["s"], trades["y"], bid, ask, mid)
        Z = np.zeros(T, np.int64)
        def sim(wb, wa, lat, q):
            res = run_market(*base_args, wb, wa, Z, Z, lat, np.full(T, q), np.full(T, q), 100.0, 500.0, yes, MK, DT)
            return res[2].sum(), res[4].sum(), res[5].sum()
        rec = {"ticker": r.ticker, "date": r.date}
        for L in LATS:
            for q in QS:
                n, m_, p_ = sim(zn, zn, L, q); rec[f"base|{L}|{q}"] = (n, m_, p_)
        for v in VENUES:
            fv, tau = venue_fv(*ven[v], o, r.floor_strike, sig)
            dfv = np.full(T, np.nan); dfv[W:] = fv[W:] - fv[:-W]
            # E6 event study
            jumps = np.flatnonzero(zn & (np.abs(np.nan_to_num(dfv)) >= 0.01) & (tau > 60))
            last = -10**9
            for k in jumps:
                if k - last < C: continue
                last = k; s = np.sign(dfv[k])
                if k + int(5 / DT) >= T or k - int(0.5 / DT) < 0: continue
                for h in H:
                    ev[v][h].append(s * (mid[k + int(round(h / DT))] - mid[k - W]))
                ev_size[v].append(abs(dfv[k])); ev_date[v].append(r.date)
            # E7 quote protection
            for th in THETAS:
                up = zn & (np.nan_to_num(dfv) >= th); dn = zn & (np.nan_to_num(dfv) <= -th)
                pa, pb = pulls_from_trigger(up), pulls_from_trigger(dn)
                # random control with the same number of triggers per side
                ru = np.zeros(T, bool); rd = np.zeros(T, bool)
                zi = np.flatnonzero(zn)
                if len(zi):
                    ru[rng.choice(zi, min(up.sum(), len(zi)), replace=False)] = True
                    rd[rng.choice(zi, min(dn.sum(), len(zi)), replace=False)] = True
                ra, rb = pulls_from_trigger(ru), pulls_from_trigger(rd)
                for L in LATS:
                    for q in QS:
                        rec[f"{v}|{th}|{L}|{q}"] = sim(zn & ~pb, zn & ~pa, L, q)
                        rec[f"rand_{v}|{th}|{L}|{q}"] = sim(zn & ~rb, zn & ~ra, L, q)
        rows.append(rec)
    per = pd.DataFrame(rows); per.to_pickle(OUT / "ms_per_market.pkl")
    res = {"n_markets": len(per), "event_study": {}, "protect": {}}
    for v in VENUES:
        sz = np.array(ev_size[v]); dt_ = np.array(ev_date[v])
        res["event_study"][v] = {"n_jumps": int(len(sz)), "mean_jump_c": float(sz.mean() * 100) if len(sz) else None,
                                 "resp_c": {str(h): float(np.nanmean(ev[v][h]) * 100) for h in H},
                                 "resp_frac": {str(h): float(np.nanmean(ev[v][h]) / sz.mean()) for h in H} if len(sz) else None}
    keys = [c for c in per.columns if "|" in c]
    test = per.date.isin(split["test"]).to_numpy(); train = per.date.isin(split["train"]).to_numpy()
    idx_te = rng.integers(0, test.sum(), (2000, test.sum()))
    def stat(col, mask):
        a = np.array(per.loc[mask, col].tolist()); return a  # (markets, 3): contracts, markout $, settle $
    for c in keys:
        for part, mask in (("train", train), ("test", test)):
            a = stat(c, mask)
            res["protect"].setdefault(c, {})[part] = {"contracts": float(a[:, 0].sum()),
                                                      "mko_c": float(a[:, 1].sum() / max(a[:, 0].sum(), 1) * 100),
                                                      "settle_c": float(a[:, 2].sum() / max(a[:, 0].sum(), 1) * 100)}
    # CIs on test: policy vs random-matched and vs baseline
    for c in keys:
        if c.startswith(("base", "rand_")): continue
        v, th, L, q = c.split("|")
        a = stat(c, test); rr = stat(f"rand_{c}", test); bb = stat(f"base|{L}|{q}", test)
        def pc(x, ix): return x[ix, 1].sum(1) / np.maximum(x[ix, 0].sum(1), 1) * 100
        res["protect"][c]["test"]["vs_random_ci"] = list(np.percentile(pc(a, idx_te) - pc(rr, idx_te), [2.5, 97.5]))
        res["protect"][c]["test"]["vs_base_ci"] = list(np.percentile(pc(a, idx_te) - pc(bb, idx_te), [2.5, 97.5]))
        res["protect"][c]["test"]["mko_ci"] = list(np.percentile(pc(a, idx_te), [2.5, 97.5]))
    json.dump(res, open(OUT / "exp_ms.json", "w"), indent=1, default=float)
    print(json.dumps(res["event_study"], indent=1))
    for v in VENUES:
        for L in LATS:
            # threshold chosen on train at q=2000 for this venue/latency
            best = max(THETAS, key=lambda th: res["protect"][f"{v}|{th}|{L}|2000.0"]["train"]["mko_c"])
            t = res["protect"][f"{v}|{best}|{L}|2000.0"]["test"]; b = res["protect"][f"base|{L}|2000.0"]["test"]
            print(f"{v:13s} L={L:<5} th*={best:<6} test mko={t['mko_c']:+.3f}c base={b['mko_c']:+.3f}c vsBase={np.round(t['vs_base_ci'],3)} vsRand={np.round(t['vs_random_ci'],3)}")


if __name__ == "__main__":
    main()

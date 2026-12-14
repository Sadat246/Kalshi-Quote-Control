"""E8: measured queue. Uses live order books recorded every 0.5 s (src/record_books.py) plus the trade tapes of
the same markets. Each second the maker joins the real best bid/ask behind the real displayed depth at that
price (measured queue), and markouts use the real book mid. Compared with assumed constant queues.
Also reports how often the trade-based book proxy (used everywhere else) matches the real best bid/ask.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from panel import ROOT, RAW
from sim import simulate
from fetch_kalshi import fetch_trades, get

OUT = Path(__file__).resolve().parents[1] / "results"
EP = pd.Timestamp(0, tz="UTC")


def load_books():
    recs = []
    for f in sorted((RAW / "books").glob("*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            yb = [(float(p), float(s)) for p, s in r["yes"]]; nb = [(float(p), float(s)) for p, s in r["no"]]
            if not yb or not nb: continue
            bp, bs = max(yb); np_, ns = max(nb)
            recs.append((r["ticker"], r["t_recv"], bp, bs, round(1 - np_, 4), ns))
    return pd.DataFrame(recs, columns=["ticker", "t", "bid", "bid_sz", "ask", "ask_sz"])


def main():
    bk = load_books()
    tickers = [t for t, g in bk.groupby("ticker") if len(g) > 1500]  # ~full 15-min coverage
    meta = {}
    for t in tickers:
        m = get(f"/markets/{t}", {})["market"]
        if m.get("result") not in ("yes", "no"): continue
        fetch_trades(t); meta[t] = m
    rows = []; agree = []; qmed = []
    for t, m in meta.items():
        o = pd.Timestamp(m["open_time"]).timestamp()
        g = bk[bk.ticker == t].copy(); g["k"] = np.floor(g.t - o).astype(int) + 1
        g = g[(g.k >= 0) & (g.k < 900)].groupby("k").last().reindex(range(900)).ffill()
        tr = pd.read_parquet(RAW / "kalshi_trades" / f"{t}.parquet")
        tt = (tr.ts - EP).dt.total_seconds().to_numpy() - o; keep = (tt >= 0) & (tt < 900)
        trades = {"t": tt[keep], "p": tr.price.to_numpy()[keep], "s": tr["size"].to_numpy()[keep], "y": tr.taker_yes.to_numpy()[keep]}
        # trade proxy for agreement check
        sec = np.floor(trades["t"]).astype(int) + 1
        pa = pd.Series(np.where(trades["y"], trades["p"], np.nan)).groupby(sec).last().reindex(range(900)).ffill()
        pb = pd.Series(np.where(~trades["y"], trades["p"], np.nan)).groupby(sec).last().reindex(range(900)).ffill()
        ok = g.bid.notna() & pa.notna() & pb.notna() & (g.bid > 0.1) & (g.ask < 0.9)
        agree.append(((np.isclose(pb[ok], g.bid[ok])) & (np.isclose(pa[ok], g.ask[ok]))).mean())
        mk = pd.DataFrame({"bid": g.bid.values, "ask": g.ask.values}); mk["mid"] = (mk.bid + mk.ask) / 2
        mk["yes"] = float(m["result"] == "yes")
        z = ((mk.mid >= 0.1) & (mk.mid <= 0.9) & (np.arange(900) <= 870)).to_numpy()
        qmed += list(g.bid_sz[z]) + list(g.ask_sz[z])
        rec = {"ticker": t}
        for name, kw in {"measured": dict(q_b=g.bid_sz.fillna(0).to_numpy(), q_a=g.ask_sz.fillna(0).to_numpy()),
                         "q0": dict(queue=0.0), "q2000": dict(queue=2000.0), "q10000": dict(queue=10000.0),
                         "trade_through_only": dict(queue=1e12)}.items():
            side, px, q, k, mko, pnl = simulate(mk, trades, z, z, lat=0.5, **kw)
            rec[f"{name}_q"] = q.sum(); rec[f"{name}_mko"] = mko.sum(); rec[f"{name}_pnl"] = pnl.sum()
        rows.append(rec)
    if not rows: print("no fully recorded settled markets yet"); return
    per = pd.DataFrame(rows); rng = np.random.default_rng(0); idx = rng.integers(0, len(per), (2000, len(per)))
    res = {"n_markets": len(per), "hours_recorded": float(len(bk) * 0.5 / 3600), "median_queue_at_best": float(np.nanmedian(qmed)),
           "proxy_matches_real_book": float(np.mean(agree)), "policies": {}}
    for name in ("measured", "q0", "q2000", "q10000", "trade_through_only"):
        q, m_ = per[f"{name}_q"].to_numpy(), per[f"{name}_mko"].to_numpy()
        bs = m_[idx].sum(1) / np.maximum(q[idx].sum(1), 1) * 100
        res["policies"][name] = {"contracts": float(q.sum()), "mko_c": float(m_.sum() / max(q.sum(), 1) * 100),
                                 "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                 "settle_c": float(per[f"{name}_pnl"].sum() / max(q.sum(), 1) * 100)}
    json.dump(res, open(OUT / "exp_queue.json", "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

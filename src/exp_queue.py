"""E8: measured queue. Uses live order books recorded every 0.5 s (src/record_books.py) plus the trade tapes of
the same markets. Each second the maker joins the real best bid/ask behind the real displayed depth at that
price (measured queue), and markouts use the real book mid. Compared with assumed constant queues.
Also reports how often the trade-based book proxy (used everywhere else) matches the real best bid/ask.

Proxy check ("policy_check" in the output): every other experiment quotes against the trade-based proxy, so here
the same policies (no-cancel baseline, volatility rule, rate-matched random, oracle, sticky quoting) are run twice
on the recorded markets, once against the real book and once against the proxy built from the same trades, each
scored on its own mid. If a policy's gain over the baseline has the same sign and size in both views, the
conclusions drawn from the proxy do not depend on its errors.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from panel import ROOT, RAW
from sim import simulate, sticky_offsets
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


def policy_check(views, lat=0.5, queue=2000.0, frac=0.3):
    """Run the same policies against the real book and against the trade proxy; markout gain vs the baseline."""
    for _, _, vs in views:
        for mk in vs.values():
            mk["rv60"] = mk.mid.diff().abs().rolling(60, min_periods=5).sum()
            mk["z"] = (mk.mid >= 0.1) & (mk.mid <= 0.9) & (np.arange(len(mk)) <= 870)
    pv = ROOT / "preds_val.parquet"
    if pv.exists():  # same cutoff as exp_sim: the (1 - frac) quantile of the volatility score on the validation dates
        thr = float(pd.read_parquet(pv, columns=["rule_vol_up"]).rule_vol_up.quantile(1 - frac)); thr_src = "validation dates"
    else:
        thr = float(pd.concat([vs["proxy"].rv60[vs["proxy"].z] for _, _, vs in views]).quantile(1 - frac)); thr_src = "recorded markets (in-sample)"
    rng = np.random.default_rng(0); rows = {"real": [], "proxy": []}
    for t, trades, vs in views:
        for name, mk in vs.items():
            z = mk.z.to_numpy(); T = len(mk)
            pull = np.nan_to_num(mk.rv60.to_numpy(), nan=-np.inf) >= thr
            rate = pull[z].mean() if z.any() else 0.0
            yd = (mk.mid.shift(-5) - mk.mid).to_numpy()
            pol = {"baseline": (z, z, None, None), "rule_vol": (z & ~pull, z & ~pull, None, None),
                   "random": (z & (rng.random(T) >= rate), z & (rng.random(T) >= rate), None, None),
                   "oracle": (z & ~(np.nan_to_num(yd) <= -0.01), z & ~(np.nan_to_num(yd) >= 0.01), None, None),
                   "sticky_2": (z, z, sticky_offsets(mk.bid.to_numpy(), 2, 1, z), sticky_offsets(mk.ask.to_numpy(), 2, -1, z))}
            rec = {"ticker": t, "pull_n": pull[z].sum(), "zone_n": z.sum()}
            for k, (wb, wa, ob, oa) in pol.items():
                side, px, q, kk, mko, pnl = simulate(mk, trades, wb, wa, ob, oa, lat=lat, queue=queue)
                rec[f"{k}_q"] = q.sum(); rec[f"{k}_mko"] = mko.sum()
            rows[name].append(rec)
    out = {"latency": lat, "queue": queue, "vol_cutoff": thr, "vol_cutoff_from": thr_src}
    n = len(views); idx = rng.integers(0, n, (2000, n))
    for name in ("real", "proxy"):
        per = pd.DataFrame(rows[name]); out[name] = {"vol_rule_pull_rate": float(per.pull_n.sum() / max(per.zone_n.sum(), 1))}
        def pc(k, ix=None):
            m_, q = per[f"{k}_mko"].to_numpy(), per[f"{k}_q"].to_numpy()
            return (m_.sum() / max(q.sum(), 1) * 100) if ix is None else m_[ix].sum(1) / np.maximum(q[ix].sum(1), 1) * 100
        base = pc("baseline", idx)
        for k in ("baseline", "rule_vol", "random", "oracle", "sticky_2"):
            bs = pc(k, idx)
            out[name][k] = {"contracts": float(per[f"{k}_q"].sum()), "mko_c": float(pc(k)),
                            "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
            if k != "baseline":
                out[name][k]["vs_baseline_ci"] = [float(np.percentile(bs - base, 2.5)), float(np.percentile(bs - base, 97.5))]
        d = pc("rule_vol", idx) - pc("random", idx)
        out[name]["rule_vol"]["vs_random_ci"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    return out


def main():
    bk = load_books()
    # ~full 15-min coverage: at least one snapshot per second on average (the grid below is 1 s) over at least 12 of the 15 minutes
    tickers = [t for t, g in bk.groupby("ticker") if len(g) >= 900 and g.t.max() - g.t.min() >= 720]
    meta = {}
    for t in tickers:
        m = get(f"/markets/{t}", {})["market"]
        if m.get("result") not in ("yes", "no"): continue
        fetch_trades(t); meta[t] = m
    rows = []; agree = []; qmed = []; views = []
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
        # the two views of the same market for the proxy check
        px_ = pd.DataFrame({"bid": pb.values, "ask": pa.values}); cr = px_.bid >= px_.ask
        px_.loc[cr, "bid"] = px_.loc[cr, "ask"] - 0.01; px_["mid"] = (px_.bid + px_.ask) / 2; px_["yes"] = mk.yes
        views.append((t, trades, {"real": mk, "proxy": px_}))
    if not rows: print("no fully recorded settled markets yet"); return
    check = policy_check(views)
    per = pd.DataFrame(rows); rng = np.random.default_rng(0); idx = rng.integers(0, len(per), (2000, len(per)))
    res = {"n_markets": len(per), "hours_recorded": float(bk.groupby("ticker").t.agg(lambda x: x.max() - x.min()).sum() / 3600), "median_queue_at_best": float(np.nanmedian(qmed)),
           "proxy_matches_real_book": float(np.mean(agree)), "policies": {}, "policy_check": check}
    for name in ("measured", "q0", "q2000", "q10000", "trade_through_only"):
        q, m_ = per[f"{name}_q"].to_numpy(), per[f"{name}_mko"].to_numpy()
        bs = m_[idx].sum(1) / np.maximum(q[idx].sum(1), 1) * 100
        res["policies"][name] = {"contracts": float(q.sum()), "mko_c": float(m_.sum() / max(q.sum(), 1) * 100),
                                 "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                 "settle_c": float(per[f"{name}_pnl"].sum() / max(q.sum(), 1) * 100)}
    json.dump(res, open(OUT / "exp_queue.json", "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

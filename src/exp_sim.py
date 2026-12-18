"""E4-E6: replay quoting policies on held-out test markets with the event-driven simulator.

Maker policies (join best bid/ask, 100 contracts, inventory cap 500):
  baseline       always quote both sides
  random_x       pull each side at random with probability x (no-skill control)
  <score>_x      pull the ask when the 'up' score is in its top x%, the bid when 'down' is (vol rule: both).
                 The cutoff is the (1-x) quantile of the score on the VALIDATION dates, so nothing about the
                 test period is used to set it; pass cutoff='test' for the old in-sample cutoff.
  rand_<score>_x pull at random with the same per-side pull rate that <score>_x realises on the test dates
  sticky_n       queue-earning maker: keep the resting order while its price is within n ticks behind the best
                 instead of re-joining (and going to the back of the queue) every time the best price moves
  fvmaker_th     forum strategy, spot-anchored quoting: step back a side by enough ticks that the quote is at least
                 th beyond the spot-implied fair value (up to 5 ticks); otherwise join
  oracle         pull a side when the realised next-5 s move is >= 1c against it (not tradeable)
Taker policy (forum 'latency arbitrage'): buy YES at the ask (sell at the bid) when the spot-implied FV exceeds
  it by more than th + taker fee 0.07 p (1-p); executed at the proxy quote one second later; 5 s cooldown per side.
Main outcome: 60 s markout per contract (cents) and settlement PnL; 95% CIs by bootstrap over markets.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from panel import ROOT, RAW
from sim import simulate, sticky_offsets

OUT = Path(__file__).resolve().parents[1] / "results"
B = 2000
rng = np.random.default_rng(0)


def load_trades(ticker, o):
    tr = pd.read_parquet(RAW / "kalshi_trades" / f"{ticker}.parquet")
    t = (tr.ts - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy() - o
    keep = (t >= 0) & (t < 900)
    return {"t": t[keep], "p": tr.price.to_numpy()[keep], "s": tr["size"].to_numpy()[keep], "y": tr.taker_yes.to_numpy()[keep]}


def zone(mk):
    return ((mk.mid >= 0.10) & (mk.mid <= 0.90) & (mk.tau >= 30)).to_numpy()


def boot(per_mkt, keys):
    """per_mkt: DataFrame rows=markets, columns <policy>_mko, <policy>_q. Returns CI of per-contract markout and of differences."""
    n = len(per_mkt); idx = rng.integers(0, n, (B, n))
    out = {}
    for k in keys:
        m = per_mkt[f"{k}_mko"].to_numpy(); q = per_mkt[f"{k}_q"].to_numpy()
        bs = m[idx].sum(1) / np.maximum(q[idx].sum(1), 1)
        out[k] = (bs.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5))
    return out, idx


def ratio_boot(per_mkt, a, b, idx):
    ma, qa = per_mkt[f"{a}_mko"].to_numpy(), per_mkt[f"{a}_q"].to_numpy()
    mb, qb = per_mkt[f"{b}_mko"].to_numpy(), per_mkt[f"{b}_q"].to_numpy()
    diff = ma[idx].sum(1) / np.maximum(qa[idx].sum(1), 1) - mb[idx].sum(1) / np.maximum(qb[idx].sum(1), 1)
    return [float(np.percentile(diff, 2.5) * 100), float(np.percentile(diff, 97.5) * 100)]


def run(queue=2000.0, lat=0.5, fracs=(0.1, 0.3, 0.5), score_names=None, tag="", preds_name="preds_test.parquet", taker=True,
        cutoff="val"):
    panel = pd.read_parquet(ROOT / "panel_lag0.parquet")
    preds = pd.read_parquet(ROOT / preds_name)
    mk_all = pd.read_parquet(RAW / "markets.parquet").set_index("ticker")
    test_t = preds.ticker.unique()
    panel = panel[panel.ticker.isin(test_t)].merge(preds.drop(columns=["date", "y_up5", "y_dn5", "y_dmid5"]), on=["ticker", "k"], how="left")
    score_names = score_names or sorted({c[:-3] for c in preds.columns if c.endswith("_up")})
    cut = pd.read_parquet(ROOT / preds_name.replace("test", "val")) if cutoff == "val" else preds
    thr = {}; rate = {}
    for s in score_names:
        for side in ("up", "dn"):
            for x in fracs:
                thr[(s, side, x)] = cut[f"{s}_{side}"].quantile(1 - x)
                rate[(s, side, x)] = float((preds[f"{s}_{side}"] >= thr[(s, side, x)]).mean())  # realised on test
    rows = []; taker_rows = []
    for tk, mk in panel.groupby("ticker", sort=False):
        mk = mk.sort_values("k").reset_index(drop=True); T = len(mk)
        o = (mk_all.loc[tk, "open_time"] - pd.Timestamp(0, tz="UTC")).total_seconds()
        tr = load_trades(tk, o); z = zone(mk)
        pol = {"baseline": (z, z, None, None)}
        for x in fracs:
            pol[f"random_{x}"] = (z & (rng.random(T) >= x), z & (rng.random(T) >= x), None, None)
            for s in score_names:
                su, sd = mk[f"{s}_up"].to_numpy(), mk[f"{s}_dn"].to_numpy()
                pull_a = np.nan_to_num(su, nan=-np.inf) >= thr[(s, "up", x)]
                pull_b = np.nan_to_num(sd, nan=-np.inf) >= thr[(s, "dn", x)]
                pol[f"{s}_{x}"] = (z & ~pull_b, z & ~pull_a, None, None)
                pol[f"rand_{s}_{x}"] = (z & (rng.random(T) >= rate[(s, "dn", x)]), z & (rng.random(T) >= rate[(s, "up", x)]), None, None)
        for n in (1, 2, 3):
            pol[f"sticky_{n}"] = (z, z, sticky_offsets(mk.bid.to_numpy(), n, 1, z), sticky_offsets(mk.ask.to_numpy(), n, -1, z))
        for th in (0.0, 0.01, 0.02):
            fv = mk.fv.to_numpy()
            off_a = np.clip(np.ceil(np.round((fv + th - mk.ask.to_numpy()) * 100, 6)), 0, 5)
            off_b = np.clip(np.ceil(np.round((mk.bid.to_numpy() - (fv - th)) * 100, 6)), 0, 5)
            pol[f"fvmaker_{th}"] = (z, z, np.nan_to_num(off_b).astype(int), np.nan_to_num(off_a).astype(int))
        yd = mk.y_dmid5.to_numpy()
        pol["oracle"] = (z & ~(np.nan_to_num(yd) <= -0.01), z & ~(np.nan_to_num(yd) >= 0.01), None, None)
        rec = {"ticker": tk}
        for name, (wb, wa, ob, oa) in pol.items():
            side, px, q, k, mko, pnl = simulate(mk, tr, wb, wa, ob, oa, lat=lat, queue=queue)
            rec[f"{name}_mko"] = mko.sum(); rec[f"{name}_q"] = q.sum(); rec[f"{name}_pnl"] = pnl.sum()
        rows.append(rec)
        if taker:
            fv, bid, ask, yes = mk.fv.to_numpy(), mk.bid.to_numpy(), mk.ask.to_numpy(), mk.yes.iloc[0]
            mid = mk.mid.to_numpy()
            for th in (0.0, 0.02, 0.05):
                pnl = mko = n = 0.0; cool_b = cool_s = -10
                for k in np.flatnonzero(z[:-61]):
                    ea, eb = ask[k + 1], bid[k + 1]  # executable one second later
                    if fv[k] - ask[k] > th + 0.07 * ask[k] * (1 - ask[k]) and k - cool_b >= 5 and ea <= fv[k]:
                        fee = 0.07 * ea * (1 - ea); pnl += yes - ea - fee; mko += mid[k + 61] - ea - fee; n += 1; cool_b = k
                    if bid[k] - fv[k] > th + 0.07 * bid[k] * (1 - bid[k]) and k - cool_s >= 5 and eb >= fv[k]:
                        fee = 0.07 * eb * (1 - eb); pnl += eb - yes - fee; mko += eb - mid[k + 61] - fee; n += 1; cool_s = k
                taker_rows.append({"ticker": tk, "th": th, "n": n, "pnl": pnl, "mko": mko})
    per = pd.DataFrame(rows)
    keys = [c[:-4] for c in per.columns if c.endswith("_mko")]
    ci, idx = boot(per, keys)
    res = {"queue": queue, "latency": lat, "n_markets": len(per), "cutoff_from": cutoff, "policies": {}}
    for k in keys:
        q = per[f"{k}_q"].sum()
        res["policies"][k] = {"contracts": float(q), "mko_c": float(per[f"{k}_mko"].sum() / max(q, 1) * 100),
                              "mko_ci": [ci[k][1] * 100, ci[k][2] * 100],
                              "settle_pnl_c": float(per[f"{k}_pnl"].sum() / max(q, 1) * 100),
                              "settle_pnl_usd_total": float(per[f"{k}_pnl"].sum())}
    for k in keys:
        if k.endswith(tuple(f"_{x}" for x in fracs)) and not k.startswith("rand"):
            sc, x = k.rsplit("_", 1)
            res["policies"][k]["pull_rate"] = [rate[(sc, "dn", float(x))], rate[(sc, "up", float(x))]]  # bid side, ask side
            res["policies"][k]["vs_random_ci"] = ratio_boot(per, k, f"rand_{k}", idx)  # rate-matched random control
        if k != "baseline": res["policies"][k]["vs_baseline_ci"] = ratio_boot(per, k, "baseline", idx)
    if taker:
        tk = pd.DataFrame(taker_rows); res["taker"] = {}
        for th, g in tk.groupby("th"):
            n = g.n.sum(); bs_idx = rng.integers(0, len(g), (B, len(g)))
            pp = g.pnl.to_numpy(); nn_ = g.n.to_numpy()
            bs = pp[bs_idx].sum(1) / np.maximum(nn_[bs_idx].sum(1), 1)
            res["taker"][str(th)] = {"trades": float(n), "settle_pnl_c_per_contract": float(pp.sum() / max(n, 1) * 100),
                                     "ci": [float(np.percentile(bs, 2.5) * 100), float(np.percentile(bs, 97.5) * 100)],
                                     "mko60_c": float(g.mko.sum() / max(n, 1) * 100),
                                     "markets_traded": int((g.n > 0).sum())}
    per.to_parquet(OUT / f"sim_per_market_q{int(queue)}_l{lat}{tag}.parquet")
    json.dump(res, open(OUT / f"exp_sim_q{int(queue)}_l{lat}{tag}.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    q = float(sys.argv[1]) if len(sys.argv) > 1 else 2000.0; l = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
    r = run(q, l, **({"cutoff": "test", "tag": "_testcut"} if sys.argv[3:] == ["testcut"] else {}))
    for k, v in sorted(r["policies"].items(), key=lambda kv: -kv[1]["mko_c"]):
        print(f"{k:22s} q={v['contracts']:>10.0f} mko={v['mko_c']:+.3f}c ci=[{v['mko_ci'][0]:+.2f},{v['mko_ci'][1]:+.2f}] settle={v['settle_pnl_c']:+.2f}c vsR={v.get('vs_random_ci')}")
    print(json.dumps(r.get("taker"), indent=1))

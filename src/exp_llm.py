"""E5: frontier-model baseline. Ask Claude (claude-opus-5-5, via the Claude Code CLI in headless mode) for
P(Kalshi mid rises >= 1c in the next 5 s) and P(falls >= 1c) on held-out test moments, given the last 30 s
of Kalshi top-of-book and order flow, with and without the Binance spot path. Scored against our models on the
same moments. Batches of 20 snapshots per call; ids are shuffled so batch position carries no information.
"""
import json, os, re, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from panel import ROOT

OUT = Path(__file__).resolve().parents[1] / "results"
CLI = os.environ.get("CLAUDE_CODE_EXECPATH", "claude")
MODEL = "claude-opus-5-5"
N, BATCH, WIN = 300, 20, 30

RULES = """You are an expert crypto market maker on Kalshi's 15-minute Bitcoin markets (series KXBTC15M).
Contract: YES pays $1 if the average of CF Benchmarks' BRTI over the final 60 seconds before close is >= the
target (the average over the 60 seconds before the market opened), else $0. Prices are in dollars (0.47 = 47c);
the tick is 1c. 'bid'/'ask' are the best YES bid/ask inferred from the most recent trades; 'flow' is signed
contracts traded that second (+ = takers buying YES, - = takers selling YES); 'n' is the number of trades.
{spot_txt}
For each snapshot, estimate the probability that the YES mid-price ((bid+ask)/2) will be at least 1c HIGHER
5 seconds after the last row, and the probability it will be at least 1c LOWER. (Both can be small; across
history roughly {base_up:.0%} of moments see a >=1c rise and {base_dn:.0%} a >=1c fall within 5 s.)
Reason briefly if you like, then end your reply with one JSON array, one object per snapshot:
[{{"id": "...", "p_up": 0.xx, "p_down": 0.xx}}, ...]
"""
SPOT_TXT = ("'btc' is the Binance BTCUSDT price converted to the BRTI scale (Binance + a basis fixed at open), "
            "which the settlement index tracks closely and which tends to move first.")


def snapshot(g, k, with_spot):
    w = g[(g.k > k - WIN) & (g.k <= k)]
    r = g[g.k == k].iloc[0]
    head = f"target={r.K:.2f} seconds_to_close={int(r.tau)}"
    if with_spot: head += f" btc_now={r.S:.2f}"
    cols = ["k", "bid", "ask", "sv", "ntr"] + (["S"] if with_spot else [])
    lines = [",".join(["t", "bid", "ask", "flow", "n"] + (["btc"] if with_spot else []))]
    for x in w[cols].itertuples(index=False):
        vals = [str(int(x.k - k)), f"{x.bid:.2f}", f"{x.ask:.2f}", f"{x.sv:.0f}", f"{int(x.ntr)}"]
        if with_spot: vals.append(f"{x.S:.2f}")
        lines.append(",".join(vals))
    return head + "\n" + "\n".join(lines)


def ask_claude(prompt):
    r = subprocess.run([CLI, "-p", "--model", MODEL, "--output-format", "json", "--tools", "", "--", prompt],
                       capture_output=True, text=True, timeout=900)
    j = json.loads(r.stdout); txt = j["result"]
    arr = json.loads(re.findall(r"\[\s*\{.*\}\s*\]", txt, re.S)[-1])
    return arr, j.get("total_cost_usd", 0.0)


def main():
    preds = pd.read_parquet(ROOT / "preds_test.parquet")
    panel = pd.read_parquet(ROOT / "panel_lag0.parquet")
    rng = np.random.default_rng(1)
    samp = preds.sample(N, random_state=1).reset_index(drop=True)
    samp["id"] = [f"s{i:03d}" for i in rng.permutation(N)]
    base_up, base_dn = preds.y_up5.mean(), preds.y_dn5.mean()
    groups = {t: g.sort_values("k") for t, g in panel[panel.ticker.isin(samp.ticker)].groupby("ticker")}
    cache = OUT / "llm_raw.jsonl"; done = {}
    if cache.exists():
        for line in open(cache): r = json.loads(line); done[(r["cond"], r["id"])] = r
    cost = 0.0
    for cond in ("kalshi", "spot"):
        ws = cond == "spot"
        todo = samp[[(cond, i) not in done for i in samp.id]]
        for i in range(0, len(todo), BATCH):
            b = todo.iloc[i:i + BATCH]
            body = "\n\n".join(f"### snapshot id={r.id}\n" + snapshot(groups[r.ticker], r.k, ws) for r in b.itertuples())
            prompt = RULES.format(spot_txt=SPOT_TXT if ws else "", base_up=base_up, base_dn=base_dn) + "\n" + body
            for attempt in range(3):
                try: arr, c = ask_claude(prompt); break
                except Exception as e: print("retry", e, flush=True); arr, c = [], 0.0
            cost += c
            with open(cache, "a") as f:
                for a in arr:
                    rec = {"cond": cond, "id": a["id"], "p_up": float(a["p_up"]), "p_down": float(a["p_down"])}
                    done[(cond, a["id"])] = rec; f.write(json.dumps(rec) + "\n")
            print(cond, i + len(b), "/", len(todo), f"cost ${cost:.2f}", flush=True)
    res = {"model": MODEL, "n": N, "cost_usd_this_run": cost, "scores": {}}
    for cond in ("kalshi", "spot"):
        samp[f"llm_{cond}_up"] = samp.id.map(lambda i: done.get((cond, i), {}).get("p_up", np.nan))
        samp[f"llm_{cond}_dn"] = samp.id.map(lambda i: done.get((cond, i), {}).get("p_down", np.nan))
    cands = ["llm_kalshi", "llm_spot"] + sorted({c[:-3] for c in preds.columns if c.endswith("_up")})
    ok = samp.dropna(subset=["llm_kalshi_up", "llm_spot_up"])
    ok.to_parquet(OUT / "llm_scored.parquet")
    score(ok, cands, res)


def mean_auc(s, c):
    return (roc_auc_score(s.y_up5, s[f"{c}_up"]) + roc_auc_score(s.y_dn5, s[f"{c}_dn"])) / 2


def score(ok, cands, res):
    """AUCs on the scored moments, bootstrap CIs, and paired differences against the LLM (same resamples)."""
    res["n_scored"] = len(ok)
    for c in cands:
        res["scores"][c] = {"up_auc": float(roc_auc_score(ok.y_up5, ok[f"{c}_up"])), "dn_auc": float(roc_auc_score(ok.y_dn5, ok[f"{c}_dn"])),
                            "mean_auc": float(mean_auc(ok, c))}
    bi = np.random.default_rng(0).integers(0, len(ok), (2000, len(ok)))
    bs = {c: [] for c in cands}
    for ix in bi:
        s = ok.iloc[ix]
        if s.y_up5.nunique() > 1 and s.y_dn5.nunique() > 1:
            for c in cands: bs[c].append(mean_auc(s, c))
    bs = {c: np.array(v) for c, v in bs.items()}
    for c in cands:
        res["scores"][c]["mean_auc_ci"] = [float(np.percentile(bs[c], 2.5)), float(np.percentile(bs[c], 97.5))]
    res["paired_diff"] = {}
    for a, b in (("gbm_kalshi", "llm_kalshi"), ("gbm_spot", "llm_spot"), ("llm_spot", "llm_kalshi"), ("rule_vol", "llm_kalshi")):
        d = bs[a] - bs[b]
        res["paired_diff"][f"{a}_minus_{b}"] = {"diff": float(mean_auc(ok, a) - mean_auc(ok, b)),
                                                "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    json.dump(res, open(OUT / "exp_llm.json", "w"), indent=1); print(json.dumps(res, indent=1))


def rescore():
    """Recompute scores and CIs from results/llm_scored.parquet (no raw data and no API calls needed)."""
    ok = pd.read_parquet(OUT / "llm_scored.parquet"); old = json.load(open(OUT / "exp_llm.json"))
    cands = sorted({c[:-3] for c in ok.columns if c.endswith("_up")})
    score(ok, cands, {"model": old["model"], "n": old["n"], "cost_usd_this_run": old["cost_usd_this_run"], "scores": {}})


if __name__ == "__main__":
    rescore() if sys.argv[1:] == ["rescore"] else main()

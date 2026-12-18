"""Figures from results/*.json. Writes figures/fig*.png."""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parents[1] / "results"; P = Path(__file__).resolve().parents[1] / "figures"; P.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6, "axes.edgecolor": "#888",
                     "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
BLUE, ORANGE, GREEN, GREY, PURPLE = "#2a6fdb", "#e0662c", "#1a9e6a", "#8a8a8a", "#7a4fc9"
J = lambda n: json.load(open(R / n))


def fig_event_study():
    ms = J("exp_ms.json")["event_study"]
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    for v, c, lab in (("coinbase", BLUE, "Coinbase"), ("binance_spot", ORANGE, "Binance spot"), ("binance_perp", GREEN, "Binance perp")):
        e = ms[v]; h = np.array([float(k) for k in e["resp_frac"]]); f = np.array(list(e["resp_frac"].values()))
        ax.plot(h * 1000, f * 100, "-o", ms=3, color=c, label=f"{lab} ({e['n_jumps']:,} jumps)")
    ax.axvspan(-250, 0, color="#f2f2f2", zorder=0); ax.text(-125, 50, "spot\njump\nwindow", ha="center", fontsize=7, color=GREY)
    ax.set_xscale("symlog", linthresh=100, linscale=1.5); ax.set_xlim(-600, 6000)
    ax.set_xticks([-250, 0, 50, 100, 250, 1000, 5000]); ax.set_xticklabels(["-250", "0", "50", "100", "250", "1 s", "5 s"], fontsize=7)
    ax.set_ylabel("Kalshi move / spot-FV jump (%)"); ax.set_xlabel("ms relative to the end of the spot jump (symlog axis)")
    ax.axhline(100, color=GREY, lw=0.8, ls="--"); ax.legend(fontsize=7, loc="lower right")
    fig.savefig(P / "fig_event_study.png"); plt.close(fig)


def fig_latency():
    pr = J("exp_ms.json")["protect"]; lats = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0); th_all = (0.005, 0.01, 0.02)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5), sharey=False)
    for ax, q, title in ((axes[0], "0.0", "front of queue"), (axes[1], "2000.0", "2,000 contracts ahead")):
        for v, c, lab in (("coinbase", BLUE, "Coinbase"), ("binance_perp", GREEN, "Binance perp"), ("binance_spot", ORANGE, "Binance spot")):
            ys, lo, hi = [], [], []
            for L in lats:
                th = max(th_all, key=lambda t: pr[f"{v}|{t}|{L}|{q}"]["train"]["mko_c"])
                t = pr[f"{v}|{th}|{L}|{q}"]["test"]; b = pr[f"base|{L}|{q}"]["test"]
                ys.append(t["mko_c"] - b["mko_c"]); lo.append(t["vs_base_ci"][0]); hi.append(t["vs_base_ci"][1])
            x = np.array(lats) * 1000
            ax.plot(x, ys, "-o", ms=3, color=c, label=lab); ax.fill_between(x, lo, hi, color=c, alpha=0.12, lw=0)
        ax.axhline(0, color="#444", lw=0.8); ax.set_xscale("log"); ax.set_xticks(x); ax.set_xticklabels(["10", "50", "100", "250", "500", "1000"])
        ax.set_xlabel("order/cancel latency (ms)"); ax.set_title(title, fontsize=9)
    axes[0].set_ylabel("gain vs no-cancel baseline\n(¢ per contract, 60 s markout)"); axes[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(P / "fig_latency.png"); plt.close(fig)


def fig_models():
    m = J("exp_models.json")["models"]
    order = ["rule_kalshi_mom", "logit_kalshi", "gbm_kalshi", "mlp_kalshi", "gru_kalshi", "rule_spot_mom", "rule_gap",
             "logit_spot", "gbm_spot", "mlp_spot", "gru_spot"]
    llm = J("exp_llm.json")["scores"] if (R / "exp_llm.json").exists() else {}
    names = {"rule_kalshi_mom": "Kalshi momentum rule", "logit_kalshi": "Logistic", "gbm_kalshi": "Grad. boosting",
             "mlp_kalshi": "MLP", "gru_kalshi": "GRU (sequence)", "rule_spot_mom": "Spot momentum rule", "rule_gap": "Spot FV-gap rule",
             "logit_spot": "Logistic", "gbm_spot": "Grad. boosting", "mlp_spot": "MLP", "gru_spot": "GRU (sequence)"}
    vals = [(m[k]["up_auc"] + m[k]["dn_auc"]) / 2 for k in order]
    cols = [GREY] * 5 + [BLUE] * 6
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    y = np.arange(len(order))[::-1]
    ax.barh(y, np.array(vals) - 0.5, left=0.5, color=cols, height=0.65)
    for yi, v in zip(y, vals): ax.text(v + 0.002, yi, f"{v:.3f}", va="center", fontsize=7)
    ax.set_yticks(y); ax.set_yticklabels([names[k] for k in order], fontsize=7.5)
    ax.set_xlim(0.5, 0.62); ax.set_xlabel("test AUC, mean of up/down (0.5 = chance)")
    ax.text(0.502, y[2], "Kalshi-only", fontsize=7, color=GREY, va="center", ha="left", alpha=0)  # spacer
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=GREY, label="Kalshi-only features"), Patch(color=BLUE, label="+ spot (Binance) features")], fontsize=7, loc="upper right")
    fig.savefig(P / "fig_models.png"); plt.close(fig)


def fig_policies():
    s = J("exp_sim_q2000_l0.5.json")["policies"]
    keys = [("oracle", "Oracle (perfect 5 s foresight)"), ("rule_vol_0.3", "Volatility rule, 30% cutoff"),
            ("gru_spot_0.3", "GRU + spot, 30% cutoff"), ("gbm_spot_0.3", "Grad. boosting + spot, 30%"), ("rule_gap_0.3", "Spot FV-gap rule, 30%"),
            ("mlp_kalshi_0.3", "MLP Kalshi-only, 30%"), ("random_0.3", "Random pulls, 30%"), ("fvmaker_0.01", "Forum: quote around spot FV"),
            ("baseline", "Baseline (always quote)")]
    keys = [(k, n) for k, n in keys if k in s]
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    y = np.arange(len(keys))[::-1]
    for yi, (k, n) in zip(y, keys):
        v = s[k]; c = GREEN if k == "oracle" else (GREY if k in ("baseline", "random_0.3") else BLUE)
        ax.barh(yi, v["mko_c"], color=c, height=0.6); ax.plot(v["mko_ci"], [yi, yi], color="#222", lw=1)
    ax.axvline(0, color="#444", lw=0.8); ax.set_yticks(y); ax.set_yticklabels([n for _, n in keys], fontsize=7.5)
    ax.set_xlabel("60 s markout per contract filled (¢), 95% CI over test markets")
    fig.savefig(P / "fig_policies.png"); plt.close(fig)


if __name__ == "__main__":
    for f in (fig_event_study, fig_latency, fig_models, fig_policies):
        try: f(); print("ok", f.__name__)
        except Exception as e: print("FAIL", f.__name__, repr(e))

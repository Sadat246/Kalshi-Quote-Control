"""E3: forecast the next-5 s Kalshi mid move (>= 1c up, >= 1c down) with and without spot information.

Split by calendar date (train / validation / test). Feature sets: Kalshi-only vs Kalshi+spot.
Models: logistic regression, histogram gradient boosting, MLP(64-32), GRU over the last 30 s,
plus parameter-free rules (spot-FV gap, spot momentum, Kalshi volatility).
Writes results/exp_models.json, data/preds_test.parquet (test-set scores used by the simulator) and
data/preds_val.parquet (validation-set scores, from which the simulator takes its cancel cutoffs).
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from panel import KALSHI_FEATS, SPOT_FEATS, ROOT

OUT = Path(__file__).resolve().parents[1] / "results"
torch.manual_seed(0); np.random.seed(0)
SEQ_COLS = ["k_ret1", "sv1", "vol1", "s_ret1", "fv_chg1", "gap", "spread", "b_imb"]
SEQ_STATIC = ["tau", "mid", "sig", "edge_dist"]
L = 30


def split_dates(d):
    dates = sorted(d.date.unique()); n = len(dates)
    tr = dates[: int(round(n * 0.6))]; va = dates[int(round(n * 0.6)): int(round(n * 0.75))]; te = dates[int(round(n * 0.75)):]
    return tr, va, te


def usable(d):
    return d[(d.mid >= 0.10) & (d.mid <= 0.90) & (d.tau >= 30) & d.y_dmid5.notna() & d.k_ret60.notna()].copy()


def metrics(y, p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return {"auc": float(roc_auc_score(y, p)), "logloss": float(log_loss(y, p)), "brier": float(brier_score_loss(y, p)),
            "base_rate": float(y.mean())}


class GRUNet(nn.Module):
    def __init__(self, nin, nstat):
        super().__init__(); self.gru = nn.GRU(nin, 32, batch_first=True)
        self.head = nn.Sequential(nn.Linear(32 + nstat, 32), nn.ReLU(), nn.Linear(32, 2))
    def forward(self, x, s):
        _, h = self.gru(x); return self.head(torch.cat([h[-1], s], 1))


def seq_tensor(d, idx, cols, mu, sd):
    """Windows of the last L seconds within each market, ending at the rows in idx (positions into d)."""
    X = ((d[cols].to_numpy(np.float32) - mu) / sd); X = np.nan_to_num(X)
    start = d.groupby("ticker", sort=False).cumcount().to_numpy()
    out = np.zeros((len(idx), L, len(cols)), np.float32)
    for j in range(L):
        src = idx - (L - 1 - j); ok = start[idx] >= (L - 1 - j)
        out[ok, j] = X[src[ok]]
    return out


def train_gru(full, rows_tr, rows_va, rows_te, cols):
    mu = full[cols].iloc[rows_tr].mean().to_numpy(np.float32); sd = full[cols].iloc[rows_tr].std().to_numpy(np.float32) + 1e-6
    smu = full[SEQ_STATIC].iloc[rows_tr].mean().to_numpy(np.float32); ssd = full[SEQ_STATIC].iloc[rows_tr].std().to_numpy(np.float32) + 1e-6
    def mk(rows):
        x = torch.tensor(seq_tensor(full, rows, cols, mu, sd))
        s = torch.tensor(np.nan_to_num((full[SEQ_STATIC].iloc[rows].to_numpy(np.float32) - smu) / ssd))
        y = torch.tensor(full[["y_up5", "y_dn5"]].iloc[rows].to_numpy(np.float32)); return x, s, y
    rng = np.random.default_rng(0)
    if len(rows_tr) > 400_000: rows_tr = np.sort(rng.choice(rows_tr, 400_000, replace=False))
    xtr, s_tr, ytr = mk(rows_tr); xva, sva, yva = mk(rows_va)
    net = GRUNet(len(cols), len(SEQ_STATIC)); opt = torch.optim.Adam(net.parameters(), 1e-3); lf = nn.BCEWithLogitsLoss()
    best, best_state, bad = 1e9, None, 0
    for ep in range(30):
        net.train(); perm = torch.randperm(len(xtr))
        for i in range(0, len(perm), 1024):
            b = perm[i:i + 1024]; opt.zero_grad(); loss = lf(net(xtr[b], s_tr[b]), ytr[b]); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): v = lf(net(xva, sva), yva).item()
        if v < best - 1e-5: best, best_state, bad = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 3: break
    net.load_state_dict(best_state); net.eval()
    def score(x, s):
        with torch.no_grad(): return torch.sigmoid(torch.cat([net(x[i:i + 8192], s[i:i + 8192]) for i in range(0, len(x), 8192)])).numpy()
    xte, ste, _ = mk(rows_te)
    p = score(xte, ste); pv = score(xva, sva)
    return p[:, 0], p[:, 1], pv[:, 0], pv[:, 1]


def main(panel="panel_lag0.parquet", tag=""):
    full = pd.read_parquet(ROOT / panel).reset_index(drop=True)
    d = usable(full); tr_d, va_d, te_d = split_dates(d)
    rows = {k: d.index[d.date.isin(v)].to_numpy() for k, v in (("tr", tr_d), ("va", va_d), ("te", te_d))}
    tr, va, te = (d.loc[rows[k]] for k in ("tr", "va", "te"))
    res = {"split": {"train": tr_d, "val": va_d, "test": te_d},
           "n_rows": {"train": len(tr), "val": len(va), "test": len(te)},
           "n_markets": {"train": tr.ticker.nunique(), "val": va.ticker.nunique(), "test": te.ticker.nunique()},
           "models": {}}
    preds = te[["ticker", "k", "date", "y_up5", "y_dn5", "y_dmid5"]].copy()
    pval = va[["ticker", "k", "date", "y_up5", "y_dn5", "y_dmid5"]].copy()  # same scores on the validation dates
    # rules (no fitting): higher score = more likely up
    rules = {"rule_gap": "gap", "rule_spot_mom": "s_ret2", "rule_kalshi_mom": "k_ret5"}
    for name, col in rules.items():
        s = te[col].fillna(0).to_numpy(); sv = va[col].fillna(0).to_numpy()
        res["models"][name] = {"up_auc": float(roc_auc_score(te.y_up5, s)), "dn_auc": float(roc_auc_score(te.y_dn5, -s))}
        preds[f"{name}_up"] = s; preds[f"{name}_dn"] = -s
        pval[f"{name}_up"] = sv; pval[f"{name}_dn"] = -sv
    vol = te.k_rv60.fillna(0).to_numpy()
    res["models"]["rule_vol"] = {"up_auc": float(roc_auc_score(te.y_up5, vol)), "dn_auc": float(roc_auc_score(te.y_dn5, vol))}
    preds["rule_vol_up"] = vol; preds["rule_vol_dn"] = vol
    pval["rule_vol_up"] = pval["rule_vol_dn"] = va.k_rv60.fillna(0).to_numpy()
    fsets = {"kalshi": KALSHI_FEATS, "spot": KALSHI_FEATS + SPOT_FEATS}
    learners = {
        "logit": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=0.1)),
        "gbm": lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                      early_stopping=True, validation_fraction=0.15, random_state=0),
        "mlp": lambda: make_pipeline(StandardScaler(), MLPClassifier((64, 32), early_stopping=True, max_iter=60, random_state=0)),
    }
    sub = tr.sample(min(len(tr), 500_000), random_state=0)
    for fs, cols in fsets.items():
        Xtr = sub[cols].fillna(0).to_numpy(); Xte = te[cols].fillna(0).to_numpy(); Xva = va[cols].fillna(0).to_numpy()
        for ln, mkm in learners.items():
            t0 = time.time(); out = {}
            for tgt in ("up", "dn"):
                m = mkm().fit(Xtr, sub[f"y_{tgt}5"]); p = m.predict_proba(Xte)[:, 1]
                out[tgt] = metrics(te[f"y_{tgt}5"].to_numpy(), p); preds[f"{ln}_{fs}_{tgt}"] = p
                pval[f"{ln}_{fs}_{tgt}"] = m.predict_proba(Xva)[:, 1]
            res["models"][f"{ln}_{fs}"] = {"up_auc": out["up"]["auc"], "dn_auc": out["dn"]["auc"], "detail": out, "sec": round(time.time() - t0, 1)}
            print(ln, fs, round(out["up"]["auc"], 4), round(out["dn"]["auc"], 4), flush=True)
        seq = [c for c in SEQ_COLS if fs == "spot" or c in ("k_ret1", "sv1", "vol1", "spread")]
        t0 = time.time(); pu, pdn, pu_va, pdn_va = train_gru(full, rows["tr"], rows["va"], rows["te"], seq)
        res["models"][f"gru_{fs}"] = {"up_auc": float(roc_auc_score(te.y_up5, pu)), "dn_auc": float(roc_auc_score(te.y_dn5, pdn)),
                                     "detail": {"up": metrics(te.y_up5.to_numpy(), pu), "dn": metrics(te.y_dn5.to_numpy(), pdn)},
                                     "sec": round(time.time() - t0, 1)}
        preds[f"gru_{fs}_up"] = pu; preds[f"gru_{fs}_dn"] = pdn
        pval[f"gru_{fs}_up"] = pu_va; pval[f"gru_{fs}_dn"] = pdn_va
        print("gru", fs, res["models"][f"gru_{fs}"]["up_auc"], res["models"][f"gru_{fs}"]["dn_auc"], flush=True)
    # direction accuracy among rows that actually moved >= 1c
    mv = preds.y_dmid5.abs() >= 0.01
    for k in res["models"]:
        su, sd = preds[f"{k}_up"], preds[f"{k}_dn"]
        res["models"][k]["dir_acc_on_moves"] = float(((su - sd)[mv] > 0).eq(preds.y_dmid5[mv] > 0).mean()) if k != "rule_vol" else None
    preds.to_parquet(ROOT / f"preds_test{tag}.parquet"); pval.to_parquet(ROOT / f"preds_val{tag}.parquet")
    json.dump(res, open(OUT / f"exp_models{tag}.json", "w"), indent=1, default=str)
    print(json.dumps({k: (round(v["up_auc"], 4), round(v["dn_auc"], 4), v.get("dir_acc_on_moves")) for k, v in res["models"].items()}, indent=1))


if __name__ == "__main__":
    main(*(sys.argv[1:]))

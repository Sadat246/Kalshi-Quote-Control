"""Settlement-level experiments on every market with Binance coverage (needs no trade tapes).

E0  Spot proxy validity: Binance + open basis vs the official expiration_value (60 s BRTI average).
E1  Fair-value calibration: Brier / log loss of the spot-implied FV at fixed minutes before close.
E2  Forum strategy 'previous-window momentum': does the last outcome predict the next?
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from panel import load_binance, fair_value, RAW

OUT = Path(__file__).resolve().parents[1] / "results"; OUT.mkdir(exist_ok=True)


def main():
    m = pd.read_parquet(RAW / "markets.parquet"); b = load_binance()
    ep = pd.Timestamp(0, tz="UTC")
    m["o"] = (m.open_time - ep).dt.total_seconds().astype(int); m["c"] = (m.close_time - ep).dt.total_seconds().astype(int)
    m = m[(m.o - 960 >= b.index[0]) & (m.c <= b.index[-1]) & m.expiration_value.notna()].copy()
    close = b.close; lr = np.log(close).diff(); sig_all = lr.rolling(900, min_periods=300).std()
    rows = []
    for r in m.itertuples():
        basis = r.floor_strike - close.loc[r.o - 59:r.o].mean()
        A_pred = close.loc[r.c - 59:r.c].mean() + basis
        rec = {"ticker": r.ticker, "yes": float(r.result == "yes"), "basis": basis, "A_pred": A_pred,
               "A_true": r.expiration_value, "K": r.floor_strike}
        for mins in (14, 10, 5, 3, 1):
            t = r.c - 60 * mins; tau = 60.0 * mins
            S = close.loc[t] + basis; sg = sig_all.loc[t]
            rec[f"fv_{mins}"] = float(fair_value(np.array([S]), r.floor_strike, np.array([tau]), np.array([sg]), np.array([S]))[0])
        rows.append(rec)
    d = pd.DataFrame(rows)
    err = d.A_pred - d.A_true
    res = {"n_markets": len(d),
           "E0_abs_err_usd_median": float(err.abs().median()), "E0_abs_err_usd_p90": float(err.abs().quantile(.9)),
           "E0_outcome_agreement": float(((d.A_pred >= d.K) == (d.A_true >= d.K)).mean()),
           "base_rate_yes": float(d.yes.mean())}
    for mins in (14, 10, 5, 3, 1):
        p = d[f"fv_{mins}"].clip(1e-4, 1 - 1e-4)
        res[f"E1_brier_{mins}m"] = float(((p - d.yes) ** 2).mean())
        res[f"E1_logloss_{mins}m"] = float(-(d.yes * np.log(p) + (1 - d.yes) * np.log(1 - p)).mean())
    # reliability curve at 5 minutes
    bins = pd.cut(d.fv_5, np.linspace(0, 1, 11))
    res["E1_reliability_5m"] = d.groupby(bins, observed=True).agg(pred=("fv_5", "mean"), obs=("yes", "mean"), n=("yes", "size")).round(3).reset_index(drop=True).to_dict("list")
    # E2 previous-window momentum
    y = d.yes.to_numpy(); prev, nxt = y[:-1], y[1:]
    res["E2_P_yes_given_prev_yes"] = float(nxt[prev == 1].mean()); res["E2_P_yes_given_prev_no"] = float(nxt[prev == 0].mean())
    res["E2_n"] = int(len(prev))
    d.to_parquet(OUT / "settlement_level.parquet")
    json.dump(res, open(OUT / "exp_settlement.json", "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

"""Build the per-second panel: Kalshi book proxy + trade flow + Binance spot + spot-implied fair value.

Alignment (no lookahead): the row for second t uses Kalshi trades with ts <= t and Binance 1s klines
that closed by t - SPOT_LAG (a kline opening at u closes at u+1).

Fair value. The contract pays 1 if A_end >= K, where A_end = mean of BRTI over the last 60 s and
K = floor_strike (mean BRTI over the 60 s before open). BRTI is proxied by Binance + basis, with the
basis fixed at open: b = K - mean(Binance over the 60 s before open). Under driftless Brownian motion
in log price with per-second vol s:
  tau > 60 : log A_end ~ N(log S_t, s^2 (tau - 40))      (an average over 60 s has variance 60/3)
  tau <= 60: A_end = ((60-tau) * A_obs + tau * Avg_future) / 60, with Var(Avg_future) = s^2 tau / 3
FV = P(A_end >= K). s is trailing 15-min realized vol of Binance 1s log returns (floored).
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1] / "data"
RAW = ROOT / "raw"


def load_binance():
    p = ROOT / "binance_1s.parquet"
    if p.exists(): return pd.read_parquet(p)
    fr = []
    for f in sorted((RAW / "binance").glob("BTCUSDT-1s-*.csv")):
        d = pd.read_csv(f, header=None, usecols=[0, 4, 5, 9])
        d.columns = ["open_us", "close", "vol", "taker_buy_vol"]; fr.append(d)
    b = pd.concat(fr); b["t"] = (b.open_us // 1_000_000).astype(np.int64) + 1  # second at which the kline is known
    b = b.set_index("t")[["close", "vol", "taker_buy_vol"]].sort_index()
    b = b[~b.index.duplicated()]
    full = np.arange(b.index[0], b.index[-1] + 1)
    b = b.reindex(full); b["close"] = b.close.ffill(); b[["vol", "taker_buy_vol"]] = b[["vol", "taker_buy_vol"]].fillna(0)
    b.to_parquet(p); return b


def fair_value(S, K, tau, sig, A_obs):
    """Vectorised P(A_end >= K). S spot proxy, tau seconds to close, sig per-sqrt-second vol, A_obs running avg in last 60 s."""
    S, tau, sig, A_obs = map(np.asarray, (S, tau, sig, A_obs))
    out = np.empty(S.shape)
    far = tau > 60
    v = sig ** 2 * np.maximum(tau - 40, 1e-9)
    out[far] = norm.cdf((np.log(S[far] / K) - 0.5 * v[far]) / np.sqrt(v[far]))
    n = ~far
    if n.any():
        w = tau[n] / 60.0
        mean = (1 - w) * A_obs[n] + w * S[n]
        sd = w * S[n] * sig[n] * np.sqrt(np.maximum(tau[n], 1e-9) / 3)
        out[n] = norm.cdf((mean - K) / np.maximum(sd, 1e-9))
    return np.clip(out, 1e-4, 1 - 1e-4)


def build_market(row, b, spot_lag=0):
    tp = RAW / "kalshi_trades" / f"{row.ticker}.parquet"
    if not tp.exists(): return None
    tr = pd.read_parquet(tp)
    o, c = int(row.open_time.timestamp()), int(row.close_time.timestamp())
    T = c - o
    ts = (tr.ts - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy()
    tr = tr[(ts >= o) & (ts < c)]; ts = ts[(ts >= o) & (ts < c)]
    if len(tr) < 200: return None
    sec = np.floor(ts - o).astype(int) + 1  # trade at (o+k, o+k+1] is known at row k+1
    grid = np.arange(T)  # row k = time o+k
    price = tr.price.to_numpy(); size = tr["size"].to_numpy(); ty = tr.taker_yes.to_numpy()
    # book proxy: a YES-taker lifts the ask, a NO-taker hits the bid
    ask = pd.Series(np.where(ty, price, np.nan)).groupby(sec).last().reindex(grid).ffill()
    bid = pd.Series(np.where(~ty, price, np.nan)).groupby(sec).last().reindex(grid).ffill()
    sv = pd.Series(np.where(ty, size, -size)).groupby(sec).sum().reindex(grid).fillna(0)
    vol = pd.Series(size).groupby(sec).sum().reindex(grid).fillna(0)
    ntr = pd.Series(np.ones(len(sec))).groupby(sec).sum().reindex(grid).fillna(0)
    d = pd.DataFrame({"k": grid, "bid": bid.values, "ask": ask.values, "sv": sv.values, "vol": vol.values, "ntr": ntr.values})
    # resolve crossed / stale proxy: if bid >= ask keep the more recent side and step the other by one tick
    cross = d.bid >= d.ask
    d.loc[cross, "bid"] = d.loc[cross, "ask"] - 0.01
    d["mid"] = (d.bid + d.ask) / 2
    # spot
    st = o + grid - spot_lag
    S_raw = b.close.reindex(st).to_numpy()
    pre = b.close.reindex(np.arange(o - 60, o) + 1).to_numpy()  # klines closing within the 60 s before open
    basis = row.floor_strike - np.nanmean(pre)
    S = S_raw + basis
    lr = np.log(b.close).diff()
    sig = lr.rolling(900, min_periods=300).std().reindex(st).to_numpy()
    sig = np.maximum(np.nan_to_num(sig, nan=np.nanmedian(sig) if np.isfinite(sig).any() else 3e-5), 1e-5)
    tau = (T - grid).astype(float)
    # running average of S over the final 60 s (only used when tau <= 60)
    in_win = tau <= 60
    A_obs = np.where(in_win, pd.Series(np.where(in_win, S, np.nan)).expanding().mean().to_numpy(), S)
    A_obs = np.where(np.isnan(A_obs), S, A_obs)
    d["S"] = S; d["sig"] = sig; d["tau"] = tau
    d["fv"] = fair_value(S, row.floor_strike, tau, sig, A_obs)
    d["z"] = np.log(S / row.floor_strike) / (sig * np.sqrt(np.maximum(tau - 40, 1)))
    bv = b.vol.reindex(st).to_numpy(); bb = b.taker_buy_vol.reindex(st).to_numpy()
    d["b_imb"] = 2 * bb - bv
    d["ticker"] = row.ticker; d["t"] = o + grid; d["K"] = row.floor_strike; d["yes"] = float(row.result == "yes")
    d["basis"] = basis
    return d


def add_features(d):
    """Features use only information up to row t. Targets look forward and are prefixed y_."""
    g = d.groupby("ticker", sort=False)
    for h in (1, 5, 15, 60):
        d[f"k_ret{h}"] = g.mid.diff(h)
        d[f"s_ret{h}"] = np.log(d.S / g.S.shift(h)) / d.sig  # spot return in vol units
        d[f"fv_chg{h}"] = g.fv.diff(h)
        d[f"sv{h}"] = g.sv.transform(lambda x: x.rolling(h, min_periods=1).sum())
        d[f"vol{h}"] = g.vol.transform(lambda x: x.rolling(h, min_periods=1).sum())
        d[f"bimb{h}"] = g.b_imb.transform(lambda x: x.rolling(h, min_periods=1).sum())
    d["s_ret2"] = np.log(d.S / g.S.shift(2)) / d.sig
    d["ntr15"] = g.ntr.transform(lambda x: x.rolling(15, min_periods=1).sum())
    d["k_rv60"] = g.mid.transform(lambda x: x.diff().abs().rolling(60, min_periods=5).sum())
    d["spread"] = d.ask - d.bid
    d["gap"] = d.fv - d.mid  # spot-implied fair value minus Kalshi mid
    d["gap_chg5"] = g.gap.diff(5)
    d["edge_dist"] = np.minimum(d.mid, 1 - d.mid)
    d["since_trade"] = g.ntr.transform(lambda x: x.eq(0).groupby(x.ne(0).cumsum()).cumsum())
    # targets
    for h in (1, 5, 15, 60):
        d[f"y_dmid{h}"] = g.mid.shift(-h) - d.mid
    d["y_up5"] = (d.y_dmid5 >= 0.01).astype(float); d["y_dn5"] = (d.y_dmid5 <= -0.01).astype(float)
    return d


KALSHI_FEATS = ["k_ret1", "k_ret5", "k_ret15", "k_ret60", "sv1", "sv5", "sv15", "sv60", "vol1", "vol5", "vol15", "vol60",
                "ntr15", "k_rv60", "spread", "mid", "edge_dist", "tau", "since_trade"]
SPOT_FEATS = ["s_ret1", "s_ret2", "s_ret5", "s_ret15", "s_ret60", "fv", "z", "gap", "gap_chg5", "fv_chg1", "fv_chg5",
              "fv_chg15", "sig", "bimb1", "bimb5", "bimb15", "bimb60"]


def build_all(spot_lag=0, out_name=None):
    m = pd.read_parquet(RAW / "markets.parquet"); b = load_binance()
    have = {p.stem for p in (RAW / "kalshi_trades").glob("*.parquet")}
    ep = pd.Timestamp(0, tz="UTC")
    o_s = (m.open_time - ep).dt.total_seconds(); c_s = (m.close_time - ep).dt.total_seconds()
    m = m[m.ticker.isin(have) & (o_s - 60 >= b.index[0]) & (c_s <= b.index[-1])]
    parts = [x for x in (build_market(r, b, spot_lag) for r in m.itertuples()) if x is not None]
    d = add_features(pd.concat(parts, ignore_index=True))
    d["date"] = pd.to_datetime(d.t, unit="s", utc=True).dt.strftime("%Y-%m-%d")
    out = ROOT / (out_name or f"panel_lag{spot_lag}.parquet"); d.to_parquet(out)
    return d


if __name__ == "__main__":
    import sys
    lag = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    d = build_all(lag); print(d.shape, d.ticker.nunique(), "markets")

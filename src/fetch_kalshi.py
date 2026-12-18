"""Download KXBTC15M market metadata and full trade tapes from Kalshi's public REST API.

Usage: python src/fetch_kalshi.py START_DATE END_DATE [MAX_PER_DAY]   (UTC dates, inclusive, YYYY-MM-DD)
MAX_PER_DAY keeps only the first N markets of each day (a small sample for a quick end-to-end run).
Writes data/raw/markets.parquet and data/raw/kalshi_trades/<ticker>.parquet.
Resumable: tickers that already have a file are skipped.
"""
import sys, time, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd, requests

BASE = "https://api.elections.kalshi.com/trade-api/v2"
ROOT = Path(__file__).resolve().parents[1] / "data" / "raw"
S = requests.Session()
_lock = threading.Lock(); _last = [0.0]
MIN_GAP = 1 / 3.4  # token bucket: 600 pts / ~3 s, trades cost 50, recorder uses ~20 pts/s


def get(path, params):
    for attempt in range(8):
        with _lock:
            wait = _last[0] + MIN_GAP - time.time()
            if wait > 0: time.sleep(wait)
            _last[0] = time.time()
        try:
            r = S.get(BASE + path, params=params, timeout=30)
            if r.status_code == 429: time.sleep(float(r.headers.get("x-ratelimit-reset", 1))); continue
            r.raise_for_status(); return r.json()
        except requests.RequestException:
            time.sleep(2 ** attempt * 0.5)
    raise RuntimeError(f"failed {path} {params}")


def list_markets(t0, t1):
    rows, cur = [], None
    while True:
        p = {"series_ticker": "KXBTC15M", "status": "settled", "limit": 1000,
             "min_close_ts": t0, "max_close_ts": t1}
        if cur: p["cursor"] = cur
        j = get("/markets", p); rows += j["markets"]; cur = j.get("cursor")
        if not cur or not j["markets"]: break
    return rows


def fetch_trades(ticker):
    out = ROOT / "kalshi_trades" / f"{ticker}.parquet"
    if out.exists(): return
    rows, cur = [], None
    while True:
        p = {"ticker": ticker, "limit": 1000}
        if cur: p["cursor"] = cur
        j = get("/markets/trades", p); rows += j["trades"]; cur = j.get("cursor")
        if not cur or not j["trades"]: break
    if not rows: return
    df = pd.DataFrame(rows)
    df = pd.DataFrame({
        "ts": pd.to_datetime(df.created_time, utc=True, format="ISO8601"),
        "price": df.yes_price_dollars.astype(float),
        "size": df.count_fp.astype(float),
        "taker_yes": (df.taker_side == "yes"),
    }).sort_values("ts", kind="stable").reset_index(drop=True)
    tmp = out.with_suffix(".tmp"); df.to_parquet(tmp); tmp.rename(out)


if __name__ == "__main__":
    d0, d1 = sys.argv[1], sys.argv[2]
    t0 = int(pd.Timestamp(d0, tz="UTC").timestamp())
    t1 = int((pd.Timestamp(d1, tz="UTC") + pd.Timedelta(days=1)).timestamp())
    mk = list_markets(t0, t1)
    m = pd.DataFrame(mk)[["ticker", "open_time", "close_time", "floor_strike", "expiration_value", "result", "volume_fp"]]
    m["open_time"] = pd.to_datetime(m.open_time, utc=True); m["close_time"] = pd.to_datetime(m.close_time, utc=True)
    m["expiration_value"] = pd.to_numeric(m.expiration_value, errors="coerce")
    m["volume"] = m.volume_fp.astype(float); m = m.drop(columns="volume_fp").sort_values("open_time")
    if len(sys.argv) > 3: m = m.groupby(m.open_time.dt.date).head(int(sys.argv[3]))
    (ROOT / "kalshi_trades").mkdir(parents=True, exist_ok=True)
    m.to_parquet(ROOT / "markets.parquet"); print(f"{len(m)} markets", flush=True)
    done = [0]
    def job(t):
        fetch_trades(t); done[0] += 1
        if done[0] % 25 == 0: print(f"{done[0]}/{len(m)} {time.strftime('%H:%M:%S')}", flush=True)
    order = m.ticker.sample(frac=1, random_state=0)  # shuffled so a partial download spans all days
    with ThreadPoolExecutor(4) as ex: list(ex.map(job, order))
    print("DONE", flush=True)

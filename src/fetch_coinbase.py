"""Download every Coinbase BTC-USD trade (µs timestamps) between two UTC dates via the public REST API.

`after=ID` returns the 1000 trades with trade_id < ID, so the id range is split into chunks and walked backwards
in parallel. Writes data/raw/coinbase/chunk_<start>.parquet; run src/fetch_coinbase.py START END.
"""
import sys, time, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd, requests

URL = "https://api.exchange.coinbase.com/products/BTC-USD/trades"
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "coinbase"; OUT.mkdir(parents=True, exist_ok=True)
S = requests.Session(); lock = threading.Lock(); last = [0.0]; GAP = 1 / 8


def page(after):
    for a in range(60):
        with lock:
            w = last[0] + GAP - time.time()
            if w > 0: time.sleep(w)
            last[0] = time.time()
        try:
            r = S.get(URL, params={"limit": 1000, **({"after": after} if after else {})}, timeout=20)
            if r.status_code == 429: time.sleep(min(1 + a, 10)); continue
            r.raise_for_status(); return r.json()
        except requests.RequestException: time.sleep(min(2 + a, 30))
    raise RuntimeError(after)


def id_at(ts):
    """Smallest trade id whose time >= ts (binary search on `after`)."""
    lo, hi = 800_000_000, page(None)[0]["trade_id"] + 1
    while hi - lo > 1000:
        mid = (lo + hi) // 2; t = pd.Timestamp(page(mid)[0]["time"])
        if t < ts: lo = mid
        else: hi = mid
    return lo


def chunk(a, b):
    out = OUT / f"chunk_{a}.parquet"
    if out.exists(): return
    rows, after = [], b
    while after > a:
        p = page(after)
        if not p: break
        rows += p; after = p[-1]["trade_id"]
    df = pd.DataFrame(rows); df = df[df.trade_id >= a]
    df = pd.DataFrame({"id": df.trade_id.astype("int64"), "ts": pd.to_datetime(df.time, utc=True, format="ISO8601"),
                       "price": df.price.astype(float), "size": df["size"].astype(float), "taker_buy": df.side == "sell"})
    df.sort_values("id").to_parquet(out)  # Coinbase 'side' is the maker side: 'sell' maker => taker bought


if __name__ == "__main__":
    t0, t1 = pd.Timestamp(sys.argv[1], tz="UTC"), pd.Timestamp(sys.argv[2], tz="UTC") + pd.Timedelta(days=1)
    a, b = id_at(t0), id_at(t1); print("ids", a, b, flush=True)
    step = 50_000; jobs = [(x, min(x + step, b)) for x in range(a, b, step)]
    done = [0]
    def job(ab):
        chunk(*ab); done[0] += 1; print(f"{done[0]}/{len(jobs)} {time.strftime('%H:%M:%S')}", flush=True)
    with ThreadPoolExecutor(6) as ex: list(ex.map(job, jobs))
    print("DONE", flush=True)

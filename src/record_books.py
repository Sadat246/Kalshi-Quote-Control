"""Live recorder: polls the open KXBTC15M order book (depth 10) and Coinbase BTC-USD ticker every 0.5 s.

Writes one JSON line per snapshot to data/raw/books/YYYY-MM-DD.jsonl with local receipt time.
Run: python src/record_books.py   (stop with Ctrl-C / kill)
"""
import json, time, datetime as dt
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

BASE = "https://api.elections.kalshi.com/trade-api/v2"
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "books"; OUT.mkdir(parents=True, exist_ok=True)
S = requests.Session(); C = requests.Session()


def open_ticker():
    j = S.get(f"{BASE}/markets", params={"series_ticker": "KXBTC15M", "status": "open", "limit": 5}, timeout=10).json()
    m = sorted(j["markets"], key=lambda x: x["close_time"])
    return (m[0]["ticker"], m[0]["close_time"]) if m else (None, None)


def book(t):
    t0 = time.time(); r = S.get(f"{BASE}/markets/{t}/orderbook", params={"depth": 10}, timeout=5); t1 = time.time()
    return t0, t1, r.json().get("orderbook_fp", {})


def spot():
    t0 = time.time(); r = C.get("https://api.exchange.coinbase.com/products/BTC-USD/ticker", timeout=5); t1 = time.time()
    j = r.json(); return t0, t1, float(j["price"]), float(j["bid"]), float(j["ask"])


if __name__ == "__main__":
    ex = ThreadPoolExecutor(2); tick, close = None, None
    while True:
        try:
            now = time.time()
            if tick is None or now >= dt.datetime.fromisoformat(close.replace("Z", "+00:00")).timestamp():
                tick, close = open_ticker()
                if tick is None: time.sleep(2); continue
            fb, fs = ex.submit(book, tick), ex.submit(spot)
            b0, b1, ob = fb.result(); s0, s1, px, bid, ask = fs.result()
            rec = {"ticker": tick, "t_req": b0, "t_recv": b1, "yes": ob.get("yes_dollars", []), "no": ob.get("no_dollars", []),
                   "cb_t": (s0 + s1) / 2, "cb_px": px, "cb_bid": bid, "cb_ask": ask}
            with open(OUT / f"{dt.datetime.utcnow():%Y-%m-%d}.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
            time.sleep(max(0, 0.5 - (time.time() - now)))
        except Exception as e:
            print("err", repr(e), flush=True); time.sleep(1)

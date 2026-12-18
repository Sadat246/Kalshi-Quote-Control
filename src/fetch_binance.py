"""Download Binance BTCUSDT public data dumps from data.binance.vision between two UTC dates (inclusive).

Usage: python src/fetch_binance.py START_DATE END_DATE   (YYYY-MM-DD)
Per day D it writes
  data/raw/binance/BTCUSDT-1s-D.csv   1 s spot klines (unzipped; read by panel.load_binance)
  data/raw/binance_agg/spot-D.zip     spot aggTrades         (read by exp_ms.load_venue)
  data/raw/binance_agg/perp-D.zip     USD-M perpetual aggTrades
Resumable: files that already exist are skipped.
"""
import io, sys, zipfile
from pathlib import Path
import pandas as pd, requests

BASE = "https://data.binance.vision/data"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
S = requests.Session()


def download(url):
    r = S.get(url, timeout=300)
    r.raise_for_status()
    return r.content


def fetch_day(d):
    kl = RAW / "binance" / f"BTCUSDT-1s-{d}.csv"
    if not kl.exists():
        z = zipfile.ZipFile(io.BytesIO(download(f"{BASE}/spot/daily/klines/BTCUSDT/1s/BTCUSDT-1s-{d}.zip")))
        tmp = kl.with_suffix(".tmp"); tmp.write_bytes(z.read(z.namelist()[0])); tmp.rename(kl)
    for pre, market in (("spot", "spot"), ("perp", "futures/um")):
        out = RAW / "binance_agg" / f"{pre}-{d}.zip"
        if not out.exists():
            tmp = out.with_suffix(".tmp")
            tmp.write_bytes(download(f"{BASE}/{market}/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-{d}.zip")); tmp.rename(out)


if __name__ == "__main__":
    (RAW / "binance").mkdir(parents=True, exist_ok=True); (RAW / "binance_agg").mkdir(parents=True, exist_ok=True)
    for day in pd.date_range(sys.argv[1], sys.argv[2]):
        d = day.strftime("%Y-%m-%d"); fetch_day(d); print(d, flush=True)
    print("DONE", flush=True)

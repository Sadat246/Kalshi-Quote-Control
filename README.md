# Predictive Quote Control for Kalshi Crypto Markets

ECE 473 final project (Group 26). Can short-horizon forecasts tell a market maker on Kalshi's 15-minute Bitcoin markets (KXBTC15M) when a resting quote is about to be picked off, and does pulling it in time make the maker profitable?

**Answer: no, unless the maker is already near the front of the queue.**
- Spot prices (Coinbase and Binance, especially the Binance perpetual) lead Kalshi, but Kalshi absorbs about 90% of a spot jump within 100 ms.
- Pulling quotes on spot jumps helps significantly but only slightly: up to +0.19¢ per contract at 10 ms, nothing at 1 s. The maker still loses money.
- Gradient boosting, a GRU and a frontier-LLM baseline add little beyond a simple volatility rule.
- Profit is decided by queue position and latency.

## Data (all public, nothing traded)

| Source | What | Script |
|---|---|---|
| Kalshi REST API | every KXBTC15M trade, 29 Nov – 12 Dec 2026 (88.5M trades), market metadata | `src/fetch_kalshi.py` |
| Kalshi REST API (live) | order book (depth 10) and Coinbase ticker every 0.5 s | `src/record_books.py` |
| data.binance.vision | BTCUSDT 1 s klines; spot and USDⓈ-M perpetual aggTrades | see `run_all.sh` history / commands below |
| Coinbase Exchange API | every BTC-USD trade (38.4M) | `src/fetch_coinbase.py` |

Data is not committed; it is about 6 GB. To re-download it:

```bash
python -m venv .venv && .venv/bin/pip install pandas numpy scipy scikit-learn torch pyarrow requests matplotlib numba
.venv/bin/python src/fetch_kalshi.py 2026-11-29 2026-12-13          # ~10 h at Kalshi's public rate limit
.venv/bin/python src/fetch_coinbase.py 2026-11-29 2026-12-12        # ~1.5 h
# Binance: for each day D, download to data/raw/binance/ and data/raw/binance_agg/:
#   https://data.binance.vision/data/spot/daily/klines/BTCUSDT/1s/BTCUSDT-1s-D.zip   (unzip)
#   https://data.binance.vision/data/spot/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-D.zip   -> spot-D.zip
#   https://data.binance.vision/data/futures/um/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-D.zip -> perp-D.zip
```

## Experiments

`./run_all.sh` runs everything after the downloads. Results are written to `results/*.json`.

| Script | Experiment |
|---|---|
| `src/panel.py` | 1 s panel: Kalshi top-of-book proxy and order flow, Binance spot, spot-implied fair value (exact 60 s settlement averaging) |
| `src/exp_settlement.py` | spot proxy vs official settlement; fair-value calibration; previous-window momentum |
| `src/exp_market.py` | Kalshi-mid vs fair-value Brier; 1 s lead–lag; real makers' markouts over every trade |
| `src/exp_models.py` | logistic regression, gradient boosting, MLP and GRU, with Kalshi-only vs +spot features; date split; 1 s spot-delay ablation |
| `src/exp_sim.py` | quoting policies in the event-driven simulator (queue 0/2k/10k × latency 0.1/0.5/1 s); random control; oracle; forum strategies (fair-value maker, latency-arb taker) |
| `src/exp_ms.py` | 50 ms grid: event study of 674k spot jumps; spot-triggered cancels over 3 venues × 6 latencies × 2 queues vs a rate-matched random control |
| `src/exp_queue.py` | measured queue from live-recorded books; agreement of the book proxy with the real book |
| `src/exp_llm.py` | frontier-model baseline: Claude Opus 5.5 forecasts on 300 test moments, with and without spot (run via the Claude Code CLI) |
| `src/make_figures.py` | figures (written to `figures/`) |

The simulator (`src/sim.py`, numba) is unit-tested in `src/test_sim.py`. The tests cover queue consumption, trade-through, latency, cancels, the inventory cap and markouts.

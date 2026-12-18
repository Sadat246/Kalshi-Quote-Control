# Predictive Quote Control for Kalshi Crypto Markets

ECE 473 final project (Group 26). Can short-horizon forecasts tell a market maker on Kalshi's 15-minute Bitcoin markets (KXBTC15M) when a resting quote is about to be picked off, and does pulling it in time make the maker profitable?

**Answer: no, unless the maker is already near the front of the queue.**
- Spot prices (Coinbase and Binance, especially the Binance perpetual) lead Kalshi, but Kalshi absorbs about 90% of a spot jump within 100 ms.
- Pulling quotes on spot jumps helps significantly but only slightly: up to +0.19¢ per contract at 10 ms, and no significant gain at 1 s with 2,000 contracts ahead. The maker still loses money.
- Gradient boosting, a GRU and a frontier-LLM baseline add little beyond a simple volatility rule.
- Profit is decided by queue position and latency.
- The cancel cutoffs are set on validation dates and each policy is compared to a random control with the same cancel rate; the conclusions hold in calm and volatile markets, and on real recorded order books as well as the trade-based book estimate.
- A "sticky" maker that tries to earn queue position by not chasing the best price does no better than the baseline.

## Data (all public, nothing traded)

| Source | What | Script |
|---|---|---|
| Kalshi REST API | every trade in 1,447 KXBTC15M markets (88.5M trades), of which the 1,327 complete markets from 29 Nov – 12 Dec 2026 (81.4M trades) are used; market metadata | `src/fetch_kalshi.py` |
| Kalshi REST API (live) | order book (depth 10) and Coinbase ticker every 0.5 s | `src/record_books.py` |
| data.binance.vision | BTCUSDT 1 s klines; spot and USDⓈ-M perpetual aggTrades | `src/fetch_binance.py` |
| Coinbase Exchange API | every BTC-USD trade (38.4M) | `src/fetch_coinbase.py` |

Data is not committed; it is about 6 GB.

## Running it

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
./run_all.sh --quick      # small end-to-end check: 4 days x 12 markets, Binance only
./run_all.sh --download   # full data set, then every experiment (Kalshi alone takes 7 to 10 hours)
./run_all.sh              # every experiment on data already in data/
```

The download scripts are resumable, so an interrupted run can be restarted. `--quick` writes to `results/` too,
so it replaces the committed numbers with small-sample ones; use `git checkout results` to get them back.
Two steps are not part of `run_all.sh`: `src/record_books.py` records live order books and has to run for a
few hours before `src/exp_queue.py` has anything to use, and `src/exp_llm.py` calls the Claude Code CLI
(`src/exp_llm.py rescore` re-scores the saved answers in `results/llm_scored.parquet` without any calls).

## Experiments

`./run_all.sh` runs everything after the downloads. Results are written to `results/*.json`.

| Script | Experiment |
|---|---|
| `src/panel.py` | 1 s panel: Kalshi top-of-book proxy and order flow, Binance spot, spot-implied fair value (exact 60 s settlement averaging) |
| `src/exp_settlement.py` | spot proxy vs official settlement; fair-value calibration; previous-window momentum |
| `src/exp_market.py` | Kalshi-mid vs fair-value Brier; 1 s lead–lag; real makers' markouts over every trade |
| `src/exp_models.py` | logistic regression, gradient boosting, MLP and GRU, with Kalshi-only vs +spot features; date split; 1 s spot-delay ablation |
| `src/exp_sim.py` | quoting policies in the event-driven simulator (queue 0/2k/10k × latency 0.1/0.5/1 s); cancel cutoffs set on the validation dates; rate-matched random control; oracle; queue-earning "sticky" quoting; forum strategies (fair-value maker, latency-arb taker) |
| `src/exp_ms.py` | 50 ms grid: event study of 674k spot jumps; spot-triggered cancels over 3 venues × 6 latencies × 2 queues vs a rate-matched random control |
| `src/exp_queue.py` | measured queue from live-recorded books; agreement of the book proxy with the real book; the same policies run against the real book and against the proxy |
| `src/exp_regime.py` | simulator results split by volatility tercile and by US hours vs off-hours |
| `src/exp_llm.py` | frontier-model baseline: Claude Opus 5.5 forecasts on 300 test moments, with and without spot (run via the Claude Code CLI) |
| `src/make_figures.py` | figures (written to `figures/`) |

The simulator (`src/sim.py`, numba) is unit-tested in `src/test_sim.py`. The tests cover queue consumption, trade-through, latency, cancels, the inventory cap and markouts.

#!/usr/bin/env bash
# Full pipeline. Logs to results/pipeline.log.
#
#   ./run_all.sh              run every experiment on data already in data/
#   ./run_all.sh --download   download the full data set first (about 6 GB; Kalshi alone takes 10+ hours)
#   ./run_all.sh --quick      small end-to-end run: 4 days x 12 markets, Binance only (well under an hour)
#
# Needs: python -m venv .venv && .venv/bin/pip install -r requirements.txt
# Not run here: src/record_books.py (live order-book recorder; run it for a few hours before exp_queue.py)
# and src/exp_llm.py (calls the Claude Code CLI and costs money; `exp_llm.py rescore` re-scores saved answers).
set -euo pipefail
cd "$(dirname "$0")"
PY="$PWD/.venv/bin/python"; export PYTHONUNBUFFERED=1
[ -x "$PY" ] || { echo "no .venv: run  python -m venv .venv && .venv/bin/pip install -r requirements.txt"; exit 1; }
MODE="${1:-}"
mkdir -p data/raw results
TMP="$(mktemp)"; trap 'rm -f "$TMP"' EXIT   # long outputs go here so `head` cannot break the pipe

if [ "$MODE" = "--download" ]; then
  $PY src/fetch_binance.py 2026-11-29 2026-12-12 | tee data/fetch_binance.log
  $PY src/fetch_coinbase.py 2026-11-29 2026-12-12 | tee data/fetch_coinbase.log
  $PY src/fetch_kalshi.py 2026-11-29 2026-12-13 | tee data/fetch_kalshi.log
elif [ "$MODE" = "--quick" ]; then
  $PY src/fetch_binance.py 2026-12-09 2026-12-12 | tee data/fetch_binance.log
  $PY src/fetch_kalshi.py 2026-12-09 2026-12-12 12 | tee data/fetch_kalshi.log
  export VENUES=binance_spot,binance_perp
fi
[ -f data/raw/markets.parquet ] || { echo "no data: run  ./run_all.sh --download  (or --quick)"; exit 1; }

{
rm -f data/venue_*.npz data/binance_1s.parquet   # caches built from the raw files
cd src
echo "== tests $(date)"; $PY -m pytest -q test_sim.py
echo "== panel $(date)"; $PY panel.py 0; $PY panel.py 1
echo "== settlement $(date)"; $PY exp_settlement.py > /dev/null
echo "== market $(date)"; $PY exp_market.py > /dev/null
echo "== models $(date)"; $PY exp_models.py 2>&1 | grep -v -i warn | tail -25
echo "== models lag1 $(date)"; $PY exp_models.py panel_lag1.parquet _lag1 2>&1 | grep -v -i warn | tail -25
echo "== sim grid $(date)"
for q in 0 2000 10000; do for l in 0.1 0.5 1.0; do $PY exp_sim.py $q $l > "$TMP"; head -8 "$TMP"; done; done
echo "== regimes $(date)"; $PY exp_regime.py
echo "== ms $(date)"; $PY exp_ms.py | tail -20
if ls ../data/raw/books/*.jsonl > /dev/null 2>&1; then echo "== queue $(date)"; $PY exp_queue.py > "$TMP" && head -30 "$TMP" || echo "exp_queue failed"; fi
echo "== PIPELINE DONE $(date)"
} 2>&1 | tee results/pipeline.log

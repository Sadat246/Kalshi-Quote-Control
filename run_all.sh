#!/bin/zsh
# Full pipeline: waits for downloads, then runs every experiment. Logs to results/pipeline.log
cd "$(dirname "$0")"; PY="$PWD/.venv/bin/python"; export PYTHONUNBUFFERED=1
until grep -q DONE data/fetch_kalshi.log && grep -q DONE data/fetch_coinbase.log; do sleep 60; done
rm -f data/venue_coinbase.npz data/binance_1s.parquet
cd src
set -e
echo "== panel $(date)"; $PY panel.py 0; $PY panel.py 1
echo "== settlement $(date)"; $PY exp_settlement.py > /dev/null
echo "== market $(date)"; $PY exp_market.py > /dev/null
echo "== models $(date)"; $PY exp_models.py 2>&1 | grep -v -i warn | tail -25
echo "== models lag1 $(date)"; $PY exp_models.py panel_lag1.parquet _lag1 2>&1 | grep -v -i warn | tail -25
echo "== sim grid $(date)"
for q in 0 2000 10000; do for l in 0.1 0.5 1.0; do $PY exp_sim.py $q $l | head -8; done; done
echo "== ms $(date)"; $PY exp_ms.py | tail -20
echo "== queue $(date)"; $PY exp_queue.py | head -30 || true
echo "== PIPELINE DONE $(date)"

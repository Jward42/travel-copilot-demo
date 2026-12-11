#!/usr/bin/env bash
# Three load levels against one Planner in fixture mode: 10, 25, and 50 travelers, 45 s each.
#   scripts/load_test.sh https://<planner> <label>
# Results go to evals/results/load/<label>-<users>_stats.csv (ignored); summarize with
# `uv run --no-sync python -m scripts.load_report <label>`.
set -euo pipefail
HOST=${1:?planner URL}
LABEL=${2:?label, for example before or after}
mkdir -p evals/results/load
for USERS in 10 25 50; do
  uv run --no-sync locust -f loadtest/locustfile.py --headless --host "$HOST" -u "$USERS" -r 10 -t 45s \
    --stop-timeout 120 --csv "evals/results/load/$LABEL-$USERS" --only-summary >/dev/null 2>&1 || true
  echo "level $USERS done"
done

#!/usr/bin/env bash
# Full benchmark pipeline. Run from the AI_FABLE folder with the virtual-env activated.
#
#   bash scripts/run_all.sh            # full run (GPU recommended for the neural models)
#   bash scripts/run_all.sh --quick    # ~5-10 min smoke test on a laptop CPU
#
# Steps
#   1. prepare      freeze dataset + append-only 80/10/10 split
#   2. stage sweep  every feature stage S0..S5 x {LR, XGBoost, MLP}   (incremental feature engineering)
#   3. full zoo     final two stages x all models x 3 seeds            (benchmark)
#   4. learning curve
#   5. report
set -euo pipefail
cd "$(dirname "$0")/.."
QUICK="${1:-}"
RUN="${FABLE_RUN:-benchmark}"
SEEDS="${FABLE_SEEDS:-3}"
PY="${PYTHON:-python}"

echo "== 0. device";          $PY scripts/check_gpu.py || true
echo "== 1. prepare";         $PY -m fable.prepare
echo "== 2. feature stages";  $PY -m fable.train --run "$RUN" --stages all --models LR XGB MLP --seeds "$SEEDS" --protocol both $QUICK
echo "== 3. full model zoo";  $PY -m fable.train --run "$RUN" --stages S4 S5 --models all --seeds "$SEEDS" --protocol both $QUICK
echo "== 4. learning curve";  $PY -m fable.train --run "$RUN" --learning-curve $QUICK
echo "== 5. report";          $PY -m fable.report --run "$RUN"
echo "open results/$RUN/REPORT.md"

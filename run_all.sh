#!/bin/sh
# runs everything behind the README tables.
#   sh run_all.sh [python] [main|all]
# main = main table + ablations on regress.py. all = also the ablations on trajqa.py.
# a run is skipped if its log already has a "final" line, so this can be restarted.
PY=${1:-python}
STAGE=${2:-all}
mkdir -p logs

run() { # run <script> <name> <args...>
  script=$1; name=$2; shift 2
  if grep -q "final" "logs/$name.txt" 2>/dev/null; then echo "skip $name"; return; fi
  echo "$(date +%H:%M) $name"
  PYTHONUNBUFFERED=1 $PY "$script" "$@" > "logs/$name.txt" 2>&1
}

[ -f data.npz ] || $PY simulate.py --plot figure.png > logs/simulate.txt
[ -f data_sparse.npz ] || $PY simulate.py --stride 400 --n-frames 204 --out data_sparse.npz > logs/simulate_sparse.txt
grep -q "oracle,main" results.csv 2>/dev/null || $PY oracle.py > logs/oracle_main.txt
grep -q "oracle,sparse" results.csv 2>/dev/null || $PY oracle.py --data data_sparse.npz --variant sparse > logs/oracle_sparse.txt

# main table
for s in 1 2 3; do run regress.py regress_main_s$s --seed $s; done
for s in 1 2 3; do run trajqa.py trajqa_main_s$s --seed $s; done
for s in 1 2 3; do run trajqa.py trajqa_question_only_s$s --seed $s --question-only --variant question_only --steps 500; done

# ablations + held-out block, encoder only (cheap)
for s in 1 2 3; do
  run regress.py regress_normalize_s$s --seed $s --normalize-per-trajectory --variant normalize
  run regress.py regress_sparse_s$s    --seed $s --data data_sparse.npz --variant sparse
  run regress.py regress_no_dx_s$s     --seed $s --no-dx --variant no_dx
  run regress.py regress_tokens16_s$s  --seed $s --n-tokens 16 --variant tokens16
  run regress.py regress_tokens4_s$s   --seed $s --n-tokens 4 --variant tokens4
  run regress.py regress_holdout_s$s   --seed $s --holdout --variant holdout
done

[ "$STAGE" = main ] && { $PY make_table.py; exit 0; }

# same ablations through GPT-2. slow on a laptop, ~1h per run
for s in 1 2 3; do
  run trajqa.py trajqa_tokens4_s$s   --seed $s --n-tokens 4 --variant tokens4
  run trajqa.py trajqa_tokens16_s$s  --seed $s --n-tokens 16 --variant tokens16
  run trajqa.py trajqa_normalize_s$s --seed $s --normalize-per-trajectory --variant normalize
  run trajqa.py trajqa_sparse_s$s    --seed $s --data data_sparse.npz --variant sparse
  run trajqa.py trajqa_no_dx_s$s     --seed $s --no-dx --variant no_dx
  run trajqa.py trajqa_holdout_s$s   --seed $s --holdout --variant holdout
done

$PY make_table.py

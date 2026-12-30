#!/bin/bash
# Sensitivity analyses added in the first revision (same design, seeds and look-ahead weights as run_v6.sh).
set -e
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
L="static=0.05 geometry=0.1 adaptive=0.1 learning=0.1 oracle=0.1 sweep=0 uncertainty=0"
E="python -X utf8 -W ignore src/f1/experiment4.py --days 20 --lams $L --policies sweep static adaptive learning"
C="--splits 5 --seeds 4 --kit on"
U="--area bd2012 --impute --splits 2 --seeds 3"
$E --tag v6_layergp        $C --thr 50 10 --layer_gp          >| results/v6_layergp.log 2>&1
$E --tag v6_recal          $C --thr 50 10 --recal             >| results/v6_recal.log 2>&1
$E --tag v6_bd2012_layergp $U --thr 50 10 --layer_gp          >| results/v6_bd2012_layergp.log 2>&1
$E --tag v6_bd2012_recal   $U --thr 50 10 --recal             >| results/v6_bd2012_recal.log 2>&1
$E --tag v6_joint          $C --thr 50 10 --joint 400         >| results/v6_joint.log 2>&1
echo ALL_DONE

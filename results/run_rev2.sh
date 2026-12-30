#!/bin/bash
# Runs added in revision after the kit-scale bias was found (docs/f1_final_config.md); same design as run_v6.sh.
set -e
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
L="static=0.05 geometry=0.1 adaptive=0.1 learning=0.1 oracle=0.1 sweep=0 uncertainty=0"
E="python -X utf8 -W ignore src/f1/experiment4.py --days 20 --lams $L --policies sweep static adaptive learning"
C="--splits 5 --seeds 4 --kit on"
U="--area bd2012 --impute --splits 2 --seeds 3"
$E --tag v6_kitscale         $C --thr 50 10 --kit_scale              >| results/v6_kitscale.log 2>&1
$E --tag v6_corrected        $C --thr 50 10 --kit_scale --layer_gp   >| results/v6_corrected.log 2>&1
$E --tag v6_bd2012_kitscale  $U --thr 50 10 --kit_scale              >| results/v6_bd2012_kitscale.log 2>&1
$E --tag v6_bd2012_corrected $U --thr 50 10 --kit_scale --layer_gp   >| results/v6_bd2012_corrected.log 2>&1
echo ALL_DONE

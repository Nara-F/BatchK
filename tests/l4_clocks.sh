#!/usr/bin/env bash
set -euo pipefail
mkdir -p data
echo steps,k,score_cycles,local_topk_cycles,cta_steps > data/clocks.csv
for steps in 2 4 8; do
    make build/sweep CUTLASS_FLAGS="-DBATCHK_CUTLASS -I$CUTLASS_HOME/include -DBATCHK_PHASE_CLOCKS -DBATCHK_DUAL_STEPS=$steps"
    for k in 257 512 1024; do
        build/sweep 1000000 128 1 profile dual 32 "$k" 2>> data/clocks.csv
    done
done
make build/sweep

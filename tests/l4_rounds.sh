#!/usr/bin/env bash
set -euo pipefail
mkdir -p data
for k in 10 1024; do
    bash tests/service.sh 2 32 2 50051 "$k" > "data/service$k.log" 2>&1
done
build/cuda_test cutlass > data/correctness.log
for round in 0 1 2; do
    for n in 100000 1000000 2500000; do
        build/sweep "$n" 128 20 cutlass "$round" 32 > "data/n${n}r$round.csv"
    done
    for n in 37003 370003; do
        build/sweep "$n" 128 20 heldout "$round" 32 > "data/held${n}r$round.csv"
    done
done

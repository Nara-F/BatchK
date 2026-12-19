#!/usr/bin/env bash
set -eu
# Rotate dispatch configurations across independent repetitions.
configs=("1 1" "1 32" "2 32")
for i in 0 1 2; do
    read -r lanes batch <<< "${configs[$(( (i+$1)%3 ))]}"
    echo "round=$1 lanes=$lanes batch=$batch"
    bash tests/service.sh "$lanes" "$batch" 625
done

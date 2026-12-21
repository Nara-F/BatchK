#!/usr/bin/env bash
set -euo pipefail
mkdir -p data
read -ra profiler <<< "${NCU:-ncu}"
metrics=launch__registers_per_thread,sm__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct,dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum
capture() {
    "${profiler[@]}" --profile-from-start off --csv --page raw --metrics "$metrics" \
        --log-file "data/$1.csv" build/sweep 1000000 128 1 profile "$2" "$3" "$4"
}
for mode in dual single cublas 4 fusion; do
    for b in 1 8 32; do capture "roof-${mode}-$b" "$mode" "$b" 128; done
done
for spec in 4:2:4 4:4:4 2:4:4 2:8:4 4:4:2 4:4:8; do
    IFS=: read -r rows b steps <<< "$spec"
    make build/sweep build/cuda_test CUTLASS_FLAGS="-DBATCHK_CUTLASS -I$CUTLASS_HOME/include -DBATCHK_RADIX_ROWS=$rows -DBATCHK_RADIX_B=$b -DBATCHK_DUAL_STEPS=$steps"
    build/cuda_test cutlass > "data/check-$rows-$b-$steps.log"
    for k in 256 257; do capture "radix-$rows-$b-$steps-$k" dual 32 "$k"; done
done
make build/sweep build/cuda_test

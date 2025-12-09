#!/bin/bash

module purge
module load cuda12.8/toolkit/12.8.0
module load cuda12.8/nsight/12.8.0
module load cuda12.8/profiler/12.8.0

cd /scratch/yrfenach/uni/dphpc-bfp

# capture paths in variables
NCU_BIN=$(which ncu)
LDLP="$LD_LIBRARY_PATH"

sudo env "LD_LIBRARY_PATH=$LDLP" "$NCU_BIN" \
    --set full \
    -o ncu_bench_dot \
    -f \
    ./build/test/bfp-bench --benchmark_filter=Tensor/CUDA/FP8/BlockVector_Dot_Manual_Optimized*


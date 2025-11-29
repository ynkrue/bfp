#!/usr/bin/env bash

srun -n1 build/test/bfp-bench --benchmark_filter=Tensor/CUDA/FP8/BlockVector_Dot_Manual/Block32* > output/bench/dot_manual-kernel$1.txt
srun -n1 build/test/bfp-bench --benchmark_filter=Tensor/CUDA/FP8/BlockVector_Dot_Manual_Tiled* > output/bench/dot_tiled-kernel$1.txt
#srun -n1 build/test/bfp-bench --benchmark_filter=Tensor/CUDA/FP32/Vector_Dot_CuBlas* > output/bench/dot_cublas.txt

#!/bin/bash
#SBATCH --job-name=benchVecDot
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
ml cuda12.8

srun /home/yrfenach/uni/dphpc-bfp/build/test/bfp-bench --benchmark_filter=Tensor/CUDA/Vector_Dot/* --benchmark_format=json > output/outVecDot.json --benchmark_repetitions=50

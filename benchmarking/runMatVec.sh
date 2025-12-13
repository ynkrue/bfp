#!/bin/bash
#SBATCH --job-name=benchMatVec
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive

./build/test/bfp-bench --benchmark_filter=Tensor/CUDA/Matrix_Vector/* --benchmark_format=json > output/outMatVec.json --benchmark_repetitions=100

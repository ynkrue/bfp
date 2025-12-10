#!/bin/bash

#SBATCH --job-name=bfp-benchmarks
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --output=output/bench-%j.out

module load cuda12.8

srun build/test/bfp-bench --benchmark_filter=Tensor/CUDA*

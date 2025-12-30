#!/bin/bash
#SBATCH --job-name=ConjGrad
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
ml cuda12.8

srun /home/yrfenach/uni/dphpc-bfp/build/test/bfp-bench --benchmark_filter=Tensor/CUDA/Conj* --benchmark_format=json > output/outConjGrad.json --benchmark_repetitions=20

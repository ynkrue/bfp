#!/bin/bash
#SBATCH --job-name=benchVecDot
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=01:00:00
#SBATCH --output=out.txt
#SBATCH --account=dphpc


./test/bfp-bench --benchmark_filter=Tensor/CUDA/Vector_Dot/* --benchmark_format=json > outVecDot.json --benchmark_repetitions=10

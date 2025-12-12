#!/bin/bash
#SBATCH --job-name=benchMatVec
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=01:00:00
#SBATCH --output=out.txt
#SBATCH --account=dphpc


./test/bfp-bench --benchmark_filter=Tensor/CUDA/Matrix_Vector/* --benchmark_format=json > outMatVec.json --benchmark_repetitions=10

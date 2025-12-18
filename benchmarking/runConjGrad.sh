#!/bin/bash
#SBATCH --job-name=ConjGrad
#SBATCH --account=dphpc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=01:00:00
#SBATCH --output=out.txt

./test/bfp-bench --benchmark_filter=Tensor/CUDA/Conj* --benchmark_format=json > output/outConjGrad.json --benchmark_repetitions=20


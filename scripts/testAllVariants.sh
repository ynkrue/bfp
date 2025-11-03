#!/usr/bin/bash

set -euo pipefail

# Define compiler flags and options
cxxFlags=(
    "-Wall -Wextra -g -O0"
    "-Wall -Wextra -g -O3 -march=native"
)

options=(
    "-DBFP_USE_CUDA=ON"
    "-DBFP_USE_CUDA=OFF"
)

# Temporary base directory for all builds
base_dir="/tmp/bfp-builds"
mkdir -p "$base_dir"

# Loop over all flag-option combinations
for flags in "${cxxFlags[@]}"; do
    for opt in "${options[@]}"; do
        echo "===================================================="
        echo "Building with flags: $flags"
        echo "and option: $opt"
        echo "===================================================="

        # Create a unique build directory under /tmp
        build_dir="$base_dir/build_$(echo "$flags $opt" | tr ' =/+' '_')"
        mkdir -p "$build_dir"

        # Configure the project
        cmake -B "$build_dir" -S . \
              -DCMAKE_BUILD_TYPE=Debug \
              -DCMAKE_CXX_FLAGS="$flags" \
              $opt

        # Build targets
        cmake --build "$build_dir" --target bfp-test bfp-bench

        # Run tests
        echo "Running tests in $build_dir..."
        "$build_dir/test/bfp-test"

        # Optionally run benchmarks
        if [[ -x "$build_dir/bench/bfp-bench" ]]; then
            echo "Running benchmark..."
            "$build_dir/bench/bfp-bench"
        fi

        echo
    done
done

echo "All builds and tests completed successfully in $base_dir."


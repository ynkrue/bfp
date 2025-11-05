#!/usr/bin/env bash

set -euo pipefail

# ------------------------------------------------------------
# Usage and argument parsing
# ------------------------------------------------------------

show_help() {
    cat <<EOF
Usage: $(basename "$0") [build_dir]

Builds and tests all CMake configurations for each combination of
(build type, compiler flags) and build options.

Options:
  -h, --help      Show this help message and exit.

Arguments:
  build_dir       Base directory for all builds (default: /tmp/bfp-builds)

Example:
  $(basename "$0") ./local-builds
EOF
}

# Handle -h / --help
if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    show_help
    exit 0
fi

# Optional argument: build directory (default = /tmp/bfp-builds)
base_dir="${1:-/tmp/bfp-builds}"
mkdir -p "$base_dir"

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

# Each entry is "BuildType|CXXFlags"
build_configs=(
    "Debug|-Wall -Wextra -g -O0 -march=core-avx2"
    "Release|-Wall -Wextra -O3 -march=core-avx2 -march=native"
)

options=(
    "-DBFP_USE_CUDA=ON"
    "-DBFP_USE_CUDA=OFF"
)

# ------------------------------------------------------------
# Build and test loop
# ------------------------------------------------------------

for cfg in "${build_configs[@]}"; do
    build_type="${cfg%%|*}"      # text before '|'
    flags="${cfg#*|}"            # text after '|'

    for opt in "${options[@]}"; do
        echo "===================================================="
        echo "Building with type: $build_type"
        echo "Flags: $flags"
        echo "Option: $opt"
        echo "===================================================="

        build_dir="$base_dir/build_${build_type}_$(echo "$flags $opt" | tr ' =/+' '_')"
        mkdir -p "$build_dir"

        cmake -B "$build_dir" -S . \
              -DCMAKE_BUILD_TYPE="$build_type" \
              -DCMAKE_CXX_FLAGS="$flags" \
              $opt

        cmake --build "$build_dir" --target bfp-test bfp-bench -j 8

        echo "Running tests in $build_dir..."
        "$build_dir/test/bfp-test"

        echo
    done
done

echo "All builds and tests completed successfully in $base_dir."

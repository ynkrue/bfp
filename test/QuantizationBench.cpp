#include "bfp/quantization/Quantizer.h"
#include "bfp/tensor/BlockVector.h"
#include <benchmark/benchmark.h>
#include <random>

namespace quant = bfp::quantization;
using MaxAbsQuant = quant::Quantizer<quant::QuantPolicy::MaxAbs>;
using L2Quant = quant::Quantizer<quant::QuantPolicy::L2Norm>;

static void setupInput(float* input, int length)
{
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-100.0f, 100.0f);
    for (int i = 0; i < length; ++i)
    {
        input[i] = dist(gen);
    }
}

static void BM_MaxAbsQuantization(benchmark::State& state)
{
    const int length = state.range(0);
    const int BlockSize = 32;
    const int n_blocks = length / BlockSize;

    std::vector<float> input(length);
    std::vector<float> scales(n_blocks, 0.0f);
    std::vector<bfp::Float8_E4M3> out(length);

    setupInput(input.data(), length);

    for (auto _ : state)
    {
        MaxAbsQuant::quantize_f32_scale<BlockSize>(input.data(), out.data(), scales.data(), length);
        benchmark::DoNotOptimize(out);
        benchmark::ClobberMemory();
    }
}

static void BM_L2Quantization(benchmark::State& state)
{
    const int length = state.range(0);
    const int BlockSize = 32;
    const int n_blocks = length / BlockSize;

    std::vector<float> input(length);
    std::vector<float> scales(n_blocks, 0.0f);
    std::vector<bfp::Float8_E4M3> out(length);

    setupInput(input.data(), length);

    for (auto _ : state)
    {
        L2Quant::quantize_f32_scale<BlockSize>(input.data(), out.data(), scales.data(), length);
        benchmark::DoNotOptimize(out);
        benchmark::ClobberMemory();
    }
}

BENCHMARK(BM_MaxAbsQuantization)
    ->Name("Quantization/MaxAbs")
    ->Arg(16)
    ->Arg(64)
    ->Arg(512)
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

BENCHMARK(BM_L2Quantization)
    ->Name("Quantization/L2")
    ->Arg(16)
    ->Arg(64)
    ->Arg(512)
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

#include "bfp/quantization/Quantizer.h"
#include "bfp/tensor/BlockVector.h"
#include "bfp/Memory.h"
#include <benchmark/benchmark.h>
#include <random>

#if BFP_CUDA_ENABLED
#include "bfp/cu/quantization/FP8_QuantizationKernels.h"
#include <cuda_runtime.h>
#endif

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
    state.SetBytesProcessed(state.iterations() * length * sizeof(float));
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
    state.SetBytesProcessed(state.iterations() * length * sizeof(float));
}


template<int BlockSize>
static void BM_MaxAbsBlock_Base(benchmark::State& state)
{
    const int length = state.range(0);
    const int n_blocks = length / BlockSize;

    std::vector<float> input(length);
    std::vector<float> scales(n_blocks, 0.0f);
    std::vector<bfp::Float8_E4M3> out(length);

    setupInput(input.data(), length);

    for (auto _ : state)
    {
        for (int i = 0; i < n_blocks; i++) {
            quant::quantize_block_maxabs<BlockSize>(
                input.data() + i * BlockSize,
                out.data() + i * BlockSize,
                scales[i]);
        }
        benchmark::DoNotOptimize(out);
        benchmark::ClobberMemory();
    }
    state.SetBytesProcessed(state.iterations() * length * sizeof(float));
}

#ifdef BFP_AVX2
template<int BlockSize>
static void BM_MaxAbsBlock_AVX2(benchmark::State& state)
{
    const int length = state.range(0);
    const int n_blocks = length / BlockSize;

    std::vector<float> input(length);
    std::vector<float> scales(n_blocks, 0.0f);
    std::vector<bfp::Float8_E4M3> out(length);

    setupInput(input.data(), length);

    for (auto _ : state)
    {
        for (int i = 0; i < n_blocks; i++) {
            quant::quantize_block_maxabs_avx2<BlockSize>(
                input.data() + i * BlockSize,
                out.data() + i * BlockSize,
                scales[i]);
        }
        benchmark::DoNotOptimize(out);
        benchmark::ClobberMemory();
    }
    state.SetBytesProcessed(state.iterations() * length * sizeof(float));
}
#endif

#ifdef BFP_OMP
template<int BlockSize>
static void BM_MaxAbsBlock_OMP(benchmark::State& state)
{
    const int length = state.range(0);
    const int n_blocks = length / BlockSize;

    std::vector<float> input(length);
    std::vector<float> scales(n_blocks, 0.0f);
    std::vector<bfp::Float8_E4M3> out(length);

    setupInput(input.data(), length);

    for (auto _ : state)
    {
        #pragma omp parallel for
        for (int i = 0; i < n_blocks; i++) {
            quant::quantize_block_maxabs<BlockSize>(
                input.data() + i * BlockSize,
                out.data() + i * BlockSize,
                scales[i]);
        }
        benchmark::DoNotOptimize(out);
        benchmark::ClobberMemory();
    }
    state.SetBytesProcessed(state.iterations() * length * sizeof(float));
}
#endif

#if defined(BFP_AVX2) && defined(BFP_OMP)
template<int BlockSize>
static void BM_MaxAbsBlock_AVX2_OMP(benchmark::State& state)
{
    const int length = state.range(0);
    const int n_blocks = length / BlockSize;

    std::vector<float> input(length);
    std::vector<float> scales(n_blocks, 0.0f);
    std::vector<bfp::Float8_E4M3> out(length);

    setupInput(input.data(), length);

    for (auto _ : state)
    {
        #pragma omp parallel for
        for (int i = 0; i < n_blocks; i++) {
            quant::quantize_block_maxabs_avx2<BlockSize>(
                input.data() + i * BlockSize,
                out.data() + i * BlockSize,
                scales[i]);
        }
        benchmark::DoNotOptimize(out);
        benchmark::ClobberMemory();
    }
    state.SetBytesProcessed(state.iterations() * length * sizeof(float));
}
#endif

template<int BlockSize>
static void BM_L2Block_Base(benchmark::State& state)
{
    const int length = state.range(0);
    const int n_blocks = length / BlockSize;

    std::vector<float> input(length);
    std::vector<float> scales(n_blocks, 0.0f);
    std::vector<bfp::Float8_E4M3> out(length);

    setupInput(input.data(), length);

    for (auto _ : state)
    {
        for (int i = 0; i < n_blocks; i++) {
            quant::quantize_block_l2_norm<BlockSize>(
                input.data() + i * BlockSize,
                out.data() + i * BlockSize,
                scales[i]);
        }
        benchmark::DoNotOptimize(out);
        benchmark::ClobberMemory();
    }
    state.SetBytesProcessed(state.iterations() * length * sizeof(float));
}

#ifdef BFP_AVX2
template<int BlockSize>
static void BM_L2Block_AVX2(benchmark::State& state)
{
    const int length = state.range(0);
    const int n_blocks = length / BlockSize;

    std::vector<float> input(length);
    std::vector<float> scales(n_blocks, 0.0f);
    std::vector<bfp::Float8_E4M3> out(length);

    setupInput(input.data(), length);

    for (auto _ : state)
    {
        for (int i = 0; i < n_blocks; i++) {
            quant::quantize_block_l2_norm_avx2<BlockSize>(
                input.data() + i * BlockSize,
                out.data() + i * BlockSize,
                scales[i]);
        }
        benchmark::DoNotOptimize(out);
        benchmark::ClobberMemory();
    }
    state.SetBytesProcessed(state.iterations() * length * sizeof(float));
}

template<int BlockSize>
static void BM_Pow2MaxAbsBlock_AVX2(benchmark::State& state)
{
    const int length = state.range(0);
    const int n_blocks = length / BlockSize;

    std::vector<float> input(length);
    std::vector<float> scales(n_blocks, 0.0f);
    std::vector<bfp::Float8_E4M3> out(length);

    setupInput(input.data(), length);

    for (auto _ : state)
    {
        for (int i = 0; i < n_blocks; i++) {
            quant::quantize_block_pow2_maxabs_avx2<BlockSize>(
                input.data() + i * BlockSize,
                out.data() + i * BlockSize,
                scales[i]);
        }
        benchmark::DoNotOptimize(out);
        benchmark::ClobberMemory();
    }
    state.SetBytesProcessed(state.iterations() * length * sizeof(float));
}
#endif

#ifdef BFP_OMP
template<int BlockSize>
static void BM_L2Block_OMP(benchmark::State& state)
{
    const int length = state.range(0);
    const int n_blocks = length / BlockSize;

    std::vector<float> input(length);
    std::vector<float> scales(n_blocks, 0.0f);
    std::vector<bfp::Float8_E4M3> out(length);

    setupInput(input.data(), length);

    for (auto _ : state)
    {
        #pragma omp parallel for
        for (int i = 0; i < n_blocks; i++) {
            quant::quantize_block_l2_norm<BlockSize>(
                input.data() + i * BlockSize,
                out.data() + i * BlockSize,
                scales[i]);
        }
        benchmark::DoNotOptimize(out);
        benchmark::ClobberMemory();
    }
    state.SetBytesProcessed(state.iterations() * length * sizeof(float));
}
#endif

#if defined(BFP_AVX2) && defined(BFP_OMP)
template<int BlockSize>
static void BM_L2Block_AVX2_OMP(benchmark::State& state)
{
    const int length = state.range(0);
    const int n_blocks = length / BlockSize;

    std::vector<float> input(length);
    std::vector<float> scales(n_blocks, 0.0f);
    std::vector<bfp::Float8_E4M3> out(length);

    setupInput(input.data(), length);

    for (auto _ : state)
    {
        #pragma omp parallel for
        for (int i = 0; i < n_blocks; i++) {
            quant::quantize_block_l2_norm_avx2<BlockSize>(
                input.data() + i * BlockSize,
                out.data() + i * BlockSize,
                scales[i]);
        }
        benchmark::DoNotOptimize(out);
        benchmark::ClobberMemory();
    }
    state.SetBytesProcessed(state.iterations() * length * sizeof(float));
}

template<int BlockSize>
static void BM_Pow2MaxAbsBlock_AVX2_OMP(benchmark::State& state)
{
    const int length = state.range(0);
    const int n_blocks = length / BlockSize;

    std::vector<float> input(length);
    std::vector<float> scales(n_blocks, 0.0f);
    std::vector<bfp::Float8_E4M3> out(length);

    setupInput(input.data(), length);

    for (auto _ : state)
    {
        #pragma omp parallel for
        for (int i = 0; i < n_blocks; i++) {
            quant::quantize_block_pow2_maxabs_avx2<BlockSize>(
                input.data() + i * BlockSize,
                out.data() + i * BlockSize,
                scales[i]);
        }
        benchmark::DoNotOptimize(out);
        benchmark::ClobberMemory();
    }
    state.SetBytesProcessed(state.iterations() * length * sizeof(float));
}
#endif

template<int BlockSize>
static void BM_Pow2MaxAbsBlock_Base(benchmark::State& state)
{
    const int length = state.range(0);
    const int n_blocks = length / BlockSize;

    std::vector<float> input(length);
    std::vector<float> scales(n_blocks, 0.0f);
    std::vector<bfp::Float8_E4M3> out(length);

    setupInput(input.data(), length);

    for (auto _ : state)
    {
        for (int i = 0; i < n_blocks; i++) {
            quant::quantize_block_pow2_maxabs<BlockSize>(
                input.data() + i * BlockSize,
                out.data() + i * BlockSize,
                scales[i]);
        }
        benchmark::DoNotOptimize(out);
        benchmark::ClobberMemory();
    }
    state.SetBytesProcessed(state.iterations() * length * sizeof(float));
}

// Bias variants - Base implementations
template<int BlockSize>
static void BM_MaxAbsBlock_Base_Bias(benchmark::State& state)
{
    const int length = state.range(0);
    const int n_blocks = length / BlockSize;

    std::vector<float> input(length);
    std::vector<float> scales(n_blocks, 0.0f);
    std::vector<float> biases(n_blocks, 0.0f);
    std::vector<bfp::Float8_E4M3> out(length);

    setupInput(input.data(), length);

    for (auto _ : state)
    {
        for (int i = 0; i < n_blocks; i++) {
            quant::quantize_block_maxabs_bias<BlockSize>(
                input.data() + i * BlockSize,
                out.data() + i * BlockSize,
                scales[i], biases[i]);
        }
        benchmark::DoNotOptimize(out);
        benchmark::ClobberMemory();
    }
    state.SetBytesProcessed(state.iterations() * length * sizeof(float));
}

template<int BlockSize>
static void BM_L2Block_Base_Bias(benchmark::State& state)
{
    const int length = state.range(0);
    const int n_blocks = length / BlockSize;

    std::vector<float> input(length);
    std::vector<float> scales(n_blocks, 0.0f);
    std::vector<float> biases(n_blocks, 0.0f);
    std::vector<bfp::Float8_E4M3> out(length);

    setupInput(input.data(), length);

    for (auto _ : state)
    {
        for (int i = 0; i < n_blocks; i++) {
            quant::quantize_block_l2_norm_bias<BlockSize>(
                input.data() + i * BlockSize,
                out.data() + i * BlockSize,
                scales[i], biases[i]);
        }
        benchmark::DoNotOptimize(out);
        benchmark::ClobberMemory();
    }
    state.SetBytesProcessed(state.iterations() * length * sizeof(float));
}

template<int BlockSize>
static void BM_Pow2MaxAbsBlock_Base_Bias(benchmark::State& state)
{
    const int length = state.range(0);
    const int n_blocks = length / BlockSize;

    std::vector<float> input(length);
    std::vector<float> scales(n_blocks, 0.0f);
    std::vector<float> biases(n_blocks, 0.0f);
    std::vector<bfp::Float8_E4M3> out(length);

    setupInput(input.data(), length);

    for (auto _ : state)
    {
        for (int i = 0; i < n_blocks; i++) {
            quant::quantize_block_pow2_maxabs_bias<BlockSize>(
                input.data() + i * BlockSize,
                out.data() + i * BlockSize,
                scales[i], biases[i]);
        }
        benchmark::DoNotOptimize(out);
        benchmark::ClobberMemory();
    }
    state.SetBytesProcessed(state.iterations() * length * sizeof(float));
}

#ifdef BFP_AVX2
// Bias variants - AVX2 implementations
template<int BlockSize>
static void BM_MaxAbsBlock_AVX2_Bias(benchmark::State& state)
{
    const int length = state.range(0);
    const int n_blocks = length / BlockSize;

    std::vector<float> input(length);
    std::vector<float> scales(n_blocks, 0.0f);
    std::vector<float> biases(n_blocks, 0.0f);
    std::vector<bfp::Float8_E4M3> out(length);

    setupInput(input.data(), length);

    for (auto _ : state)
    {
        for (int i = 0; i < n_blocks; i++) {
            quant::quantize_block_maxabs_bias_avx2<BlockSize>(
                input.data() + i * BlockSize,
                out.data() + i * BlockSize,
                scales[i], biases[i]);
        }
        benchmark::DoNotOptimize(out);
        benchmark::ClobberMemory();
    }
    state.SetBytesProcessed(state.iterations() * length * sizeof(float));
}

template<int BlockSize>
static void BM_L2Block_AVX2_Bias(benchmark::State& state)
{
    const int length = state.range(0);
    const int n_blocks = length / BlockSize;

    std::vector<float> input(length);
    std::vector<float> scales(n_blocks, 0.0f);
    std::vector<float> biases(n_blocks, 0.0f);
    std::vector<bfp::Float8_E4M3> out(length);

    setupInput(input.data(), length);

    for (auto _ : state)
    {
        for (int i = 0; i < n_blocks; i++) {
            quant::quantize_block_l2_norm_bias_avx2<BlockSize>(
                input.data() + i * BlockSize,
                out.data() + i * BlockSize,
                scales[i], biases[i]);
        }
        benchmark::DoNotOptimize(out);
        benchmark::ClobberMemory();
    }
    state.SetBytesProcessed(state.iterations() * length * sizeof(float));
}

template<int BlockSize>
static void BM_Pow2MaxAbsBlock_AVX2_Bias(benchmark::State& state)
{
    const int length = state.range(0);
    const int n_blocks = length / BlockSize;

    std::vector<float> input(length);
    std::vector<float> scales(n_blocks, 0.0f);
    std::vector<float> biases(n_blocks, 0.0f);
    std::vector<bfp::Float8_E4M3> out(length);

    setupInput(input.data(), length);

    for (auto _ : state)
    {
        for (int i = 0; i < n_blocks; i++) {
            quant::quantize_block_pow2_maxabs_bias_avx2<BlockSize>(
                input.data() + i * BlockSize,
                out.data() + i * BlockSize,
                scales[i], biases[i]);
        }
        benchmark::DoNotOptimize(out);
        benchmark::ClobberMemory();
    }
    state.SetBytesProcessed(state.iterations() * length * sizeof(float));
}
#endif

#ifdef BFP_OMP
// Bias variants - OMP implementations
template<int BlockSize>
static void BM_MaxAbsBlock_OMP_Bias(benchmark::State& state)
{
    const int length = state.range(0);
    const int n_blocks = length / BlockSize;

    std::vector<float> input(length);
    std::vector<float> scales(n_blocks, 0.0f);
    std::vector<float> biases(n_blocks, 0.0f);
    std::vector<bfp::Float8_E4M3> out(length);

    setupInput(input.data(), length);

    for (auto _ : state)
    {
        #pragma omp parallel for
        for (int i = 0; i < n_blocks; i++) {
            quant::quantize_block_maxabs_bias<BlockSize>(
                input.data() + i * BlockSize,
                out.data() + i * BlockSize,
                scales[i], biases[i]);
        }
        benchmark::DoNotOptimize(out);
        benchmark::ClobberMemory();
    }
    state.SetBytesProcessed(state.iterations() * length * sizeof(float));
}

template<int BlockSize>
static void BM_L2Block_OMP_Bias(benchmark::State& state)
{
    const int length = state.range(0);
    const int n_blocks = length / BlockSize;

    std::vector<float> input(length);
    std::vector<float> scales(n_blocks, 0.0f);
    std::vector<float> biases(n_blocks, 0.0f);
    std::vector<bfp::Float8_E4M3> out(length);

    setupInput(input.data(), length);

    for (auto _ : state)
    {
        #pragma omp parallel for
        for (int i = 0; i < n_blocks; i++) {
            quant::quantize_block_l2_norm_bias<BlockSize>(
                input.data() + i * BlockSize,
                out.data() + i * BlockSize,
                scales[i], biases[i]);
        }
        benchmark::DoNotOptimize(out);
        benchmark::ClobberMemory();
    }
    state.SetBytesProcessed(state.iterations() * length * sizeof(float));
}

template<int BlockSize>
static void BM_Pow2MaxAbsBlock_OMP(benchmark::State& state)
{
    const int length = state.range(0);
    const int n_blocks = length / BlockSize;

    std::vector<float> input(length);
    std::vector<float> scales(n_blocks, 0.0f);
    std::vector<bfp::Float8_E4M3> out(length);

    setupInput(input.data(), length);

    for (auto _ : state)
    {
        #pragma omp parallel for
        for (int i = 0; i < n_blocks; i++) {
            quant::quantize_block_pow2_maxabs<BlockSize>(
                input.data() + i * BlockSize,
                out.data() + i * BlockSize,
                scales[i]);
        }
        benchmark::DoNotOptimize(out);
        benchmark::ClobberMemory();
    }
    state.SetBytesProcessed(state.iterations() * length * sizeof(float));
}

template<int BlockSize>
static void BM_Pow2MaxAbsBlock_OMP_Bias(benchmark::State& state)
{
    const int length = state.range(0);
    const int n_blocks = length / BlockSize;

    std::vector<float> input(length);
    std::vector<float> scales(n_blocks, 0.0f);
    std::vector<float> biases(n_blocks, 0.0f);
    std::vector<bfp::Float8_E4M3> out(length);

    setupInput(input.data(), length);

    for (auto _ : state)
    {
        #pragma omp parallel for
        for (int i = 0; i < n_blocks; i++) {
            quant::quantize_block_pow2_maxabs_bias<BlockSize>(
                input.data() + i * BlockSize,
                out.data() + i * BlockSize,
                scales[i], biases[i]);
        }
        benchmark::DoNotOptimize(out);
        benchmark::ClobberMemory();
    }
    state.SetBytesProcessed(state.iterations() * length * sizeof(float));
}
#endif

#if defined(BFP_AVX2) && defined(BFP_OMP)
// Bias variants - AVX2+OMP implementations
template<int BlockSize>
static void BM_MaxAbsBlock_AVX2_OMP_Bias(benchmark::State& state)
{
    const int length = state.range(0);
    const int n_blocks = length / BlockSize;

    std::vector<float> input(length);
    std::vector<float> scales(n_blocks, 0.0f);
    std::vector<float> biases(n_blocks, 0.0f);
    std::vector<bfp::Float8_E4M3> out(length);

    setupInput(input.data(), length);

    for (auto _ : state)
    {
        #pragma omp parallel for
        for (int i = 0; i < n_blocks; i++) {
            quant::quantize_block_maxabs_bias_avx2<BlockSize>(
                input.data() + i * BlockSize,
                out.data() + i * BlockSize,
                scales[i], biases[i]);
        }
        benchmark::DoNotOptimize(out);
        benchmark::ClobberMemory();
    }
    state.SetBytesProcessed(state.iterations() * length * sizeof(float));
}

template<int BlockSize>
static void BM_L2Block_AVX2_OMP_Bias(benchmark::State& state)
{
    const int length = state.range(0);
    const int n_blocks = length / BlockSize;

    std::vector<float> input(length);
    std::vector<float> scales(n_blocks, 0.0f);
    std::vector<float> biases(n_blocks, 0.0f);
    std::vector<bfp::Float8_E4M3> out(length);

    setupInput(input.data(), length);

    for (auto _ : state)
    {
        #pragma omp parallel for
        for (int i = 0; i < n_blocks; i++) {
            quant::quantize_block_l2_norm_bias_avx2<BlockSize>(
                input.data() + i * BlockSize,
                out.data() + i * BlockSize,
                scales[i], biases[i]);
        }
        benchmark::DoNotOptimize(out);
        benchmark::ClobberMemory();
    }
    state.SetBytesProcessed(state.iterations() * length * sizeof(float));
}

template<int BlockSize>
static void BM_Pow2MaxAbsBlock_AVX2_OMP_Bias(benchmark::State& state)
{
    const int length = state.range(0);
    const int n_blocks = length / BlockSize;

    std::vector<float> input(length);
    std::vector<float> scales(n_blocks, 0.0f);
    std::vector<float> biases(n_blocks, 0.0f);
    std::vector<bfp::Float8_E4M3> out(length);

    setupInput(input.data(), length);

    for (auto _ : state)
    {
        #pragma omp parallel for
        for (int i = 0; i < n_blocks; i++) {
            quant::quantize_block_pow2_maxabs_bias_avx2<BlockSize>(
                input.data() + i * BlockSize,
                out.data() + i * BlockSize,
                scales[i], biases[i]);
        }
        benchmark::DoNotOptimize(out);
        benchmark::ClobberMemory();
    }
    state.SetBytesProcessed(state.iterations() * length * sizeof(float));
}
#endif

//BENCHMARK(BM_MaxAbsQuantization)
//    ->Name("Quantization/MaxAbs")
//    ->Arg(16)
//    ->Arg(64)
//    ->Arg(512)
//    ->Arg(4096)
//    ->Arg(32768)
//    ->Arg(262144)
//    ->Arg(2097152)
//    ->Arg(16777216)
//    ->Arg(67108864);
//
//BENCHMARK(BM_L2Quantization)
//    ->Name("Quantization/L2")
//    ->Arg(16)
//    ->Arg(64)
//    ->Arg(512)
//    ->Arg(4096)
//    ->Arg(32768)
//    ->Arg(262144)
//    ->Arg(2097152)
//    ->Arg(16777216)
//    ->Arg(67108864);

// Base (no optimizations) benchmarks
BENCHMARK(BM_MaxAbsBlock_Base<32>)
    ->Name("Quantization/MaxAbs/base/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

BENCHMARK(BM_L2Block_Base<32>)
    ->Name("Quantization/L2Norm/base/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

BENCHMARK(BM_Pow2MaxAbsBlock_Base<32>)
    ->Name("Quantization/Pow2MaxAbs/base/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

BENCHMARK(BM_MaxAbsBlock_Base_Bias<32>)
    ->Name("Quantization/MaxAbsBias/base/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

BENCHMARK(BM_L2Block_Base_Bias<32>)
    ->Name("Quantization/L2NormBias/base/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

BENCHMARK(BM_Pow2MaxAbsBlock_Base_Bias<32>)
    ->Name("Quantization/Pow2MaxAbsBias/base/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

#ifdef BFP_AVX2
BENCHMARK(BM_MaxAbsBlock_AVX2<32>)
    ->Name("Quantization/MaxAbs/avx2/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

BENCHMARK(BM_L2Block_AVX2<32>)
    ->Name("Quantization/L2Norm/avx2/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

BENCHMARK(BM_Pow2MaxAbsBlock_AVX2<32>)
    ->Name("Quantization/Pow2MaxAbs/avx2/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

BENCHMARK(BM_MaxAbsBlock_AVX2_Bias<32>)
    ->Name("Quantization/MaxAbsBias/avx2/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

BENCHMARK(BM_L2Block_AVX2_Bias<32>)
    ->Name("Quantization/L2NormBias/avx2/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

BENCHMARK(BM_Pow2MaxAbsBlock_AVX2_Bias<32>)
    ->Name("Quantization/Pow2MaxAbsBias/avx2/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);
#endif

#ifdef BFP_OMP
BENCHMARK(BM_MaxAbsBlock_OMP<32>)
    ->Name("Quantization/MaxAbs/omp/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

BENCHMARK(BM_L2Block_OMP<32>)
    ->Name("Quantization/L2Norm/omp/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

BENCHMARK(BM_Pow2MaxAbsBlock_OMP<32>)
    ->Name("Quantization/Pow2MaxAbs/omp/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

BENCHMARK(BM_MaxAbsBlock_OMP_Bias<32>)
    ->Name("Quantization/MaxAbsBias/omp/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

BENCHMARK(BM_L2Block_OMP_Bias<32>)
    ->Name("Quantization/L2NormBias/omp/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

BENCHMARK(BM_Pow2MaxAbsBlock_OMP_Bias<32>)
    ->Name("Quantization/Pow2MaxAbsBias/omp/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);
#endif

#if defined(BFP_AVX2) && defined(BFP_OMP)
BENCHMARK(BM_MaxAbsBlock_AVX2_OMP<32>)
    ->Name("Quantization/MaxAbs/avx2+omp/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

BENCHMARK(BM_L2Block_AVX2_OMP<32>)
    ->Name("Quantization/L2Norm/avx2+omp/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

BENCHMARK(BM_Pow2MaxAbsBlock_AVX2_OMP<32>)
    ->Name("Quantization/Pow2MaxAbs/avx2+omp/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

BENCHMARK(BM_MaxAbsBlock_AVX2_OMP_Bias<32>)
    ->Name("Quantization/MaxAbsBias/avx2+omp/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

BENCHMARK(BM_L2Block_AVX2_OMP_Bias<32>)
    ->Name("Quantization/L2NormBias/avx2+omp/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

BENCHMARK(BM_Pow2MaxAbsBlock_AVX2_OMP_Bias<32>)
    ->Name("Quantization/Pow2MaxAbsBias/avx2+omp/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

#endif
#if BFP_CUDA_ENABLED

// CUDA Quantization Benchmarks

template<bfp::quantization::QuantPolicy Policy, int BlockSize>
static void BM_CUDA_Quantization(benchmark::State& state)
{
    const int length = state.range(0);
    const int n_blocks = (length + BlockSize - 1) / BlockSize;

    // Host memory
    std::vector<float> hostInput(length);
    setupInput(hostInput.data(), length);

    // Device memory
    auto deviceInput = bfp::Memory<float>::alloc(length, bfp::MemoryType::DEVICE);
    auto deviceScales = bfp::Memory<float>::alloc(n_blocks, bfp::MemoryType::DEVICE);
    auto deviceBiases = bfp::Memory<float>::alloc(n_blocks, bfp::MemoryType::DEVICE);
    auto deviceElements = bfp::Memory<bfp::Float8_E4M3>::alloc(length, bfp::MemoryType::DEVICE);

    // Copy input to device
    BFP_CUDA_CHECK(cudaMemcpy(deviceInput.ptr(), hostInput.data(), 
                              length * sizeof(float), cudaMemcpyHostToDevice));

    for (auto _ : state)
    {
        bfp::quantization::launchEncodeKernel<BlockSize>(
            length, deviceInput.ptr(), deviceScales.ptr(), deviceBiases.ptr(), deviceElements.ptr());
        
        cudaDeviceSynchronize();
        
        benchmark::DoNotOptimize(deviceElements);
        benchmark::DoNotOptimize(deviceScales);
        benchmark::DoNotOptimize(deviceBiases);
    }

    state.SetBytesProcessed(state.iterations() * length * sizeof(float));
    
    deviceInput.free();
    deviceScales.free();
    deviceBiases.free();
    deviceElements.free();
}

template<bfp::quantization::QuantPolicy Policy, int BlockSize>
static void BM_CUDA_QuantizationBias(benchmark::State& state)
{
    const int length = state.range(0);
    const int n_blocks = (length + BlockSize - 1) / BlockSize;

    // Host memory
    std::vector<float> hostInput(length);
    setupInput(hostInput.data(), length);

    // Device memory
    auto deviceInput = bfp::Memory<float>::alloc(length, bfp::MemoryType::DEVICE);
    auto deviceScales = bfp::Memory<float>::alloc(n_blocks, bfp::MemoryType::DEVICE);
    auto deviceBiases = bfp::Memory<float>::alloc(n_blocks, bfp::MemoryType::DEVICE);
    auto deviceElements = bfp::Memory<bfp::Float8_E4M3>::alloc(length, bfp::MemoryType::DEVICE);

    // Copy input to device
    BFP_CUDA_CHECK(cudaMemcpy(deviceInput.ptr(), hostInput.data(), 
                              length * sizeof(float), cudaMemcpyHostToDevice));

    for (auto _ : state)
    {
        bfp::quantization::launchEncodeKernel<BlockSize>(
            length, deviceInput.ptr(), deviceScales.ptr(), 
            deviceBiases.ptr(), deviceElements.ptr());
        
        cudaDeviceSynchronize();
        
        benchmark::DoNotOptimize(deviceElements);
        benchmark::DoNotOptimize(deviceScales);
        benchmark::DoNotOptimize(deviceBiases);
    }

    state.SetBytesProcessed(state.iterations() * length * sizeof(float));
    
    deviceInput.free();
    deviceScales.free();
    deviceBiases.free();
    deviceElements.free();
}

// MaxAbs Policy Benchmarks
BENCHMARK(BM_CUDA_Quantization<bfp::quantization::QuantPolicy::MaxAbs, 32>)
    ->Name("Quantization/MaxAbs/cu/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

BENCHMARK(BM_CUDA_QuantizationBias<bfp::quantization::QuantPolicy::MaxAbs, 32>)
    ->Name("Quantization/MaxAbsBias/cu/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

// L2Norm Policy Benchmarks
BENCHMARK(BM_CUDA_Quantization<bfp::quantization::QuantPolicy::L2Norm, 32>)
    ->Name("Quantization/L2Norm/cu/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

BENCHMARK(BM_CUDA_QuantizationBias<bfp::quantization::QuantPolicy::L2Norm, 32>)
    ->Name("Quantization/L2NormBias/cu/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

// Pow2MaxAbs Policy Benchmarks
BENCHMARK(BM_CUDA_Quantization<bfp::quantization::QuantPolicy::Pow2MaxAbs, 32>)
    ->Name("Quantization/Pow2MaxAbs/cu/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

BENCHMARK(BM_CUDA_QuantizationBias<bfp::quantization::QuantPolicy::Pow2MaxAbs, 32>)
    ->Name("Quantization/Pow2MaxAbsBias/cu/32")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

// Different block sizes for MaxAbs
BENCHMARK(BM_CUDA_Quantization<bfp::quantization::QuantPolicy::MaxAbs, 64>)
    ->Name("Quantization/MaxAbs/cu/64")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

BENCHMARK(BM_CUDA_Quantization<bfp::quantization::QuantPolicy::MaxAbs, 128>)
    ->Name("Quantization/MaxAbs/cu/128")
    ->Arg(4096)
    ->Arg(32768)
    ->Arg(262144)
    ->Arg(2097152)
    ->Arg(16777216)
    ->Arg(67108864);

#endif // BFP_CUDA_ENABLED

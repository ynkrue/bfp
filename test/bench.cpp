#include <benchmark/benchmark.h>

static void BM_HelloWorld(benchmark::State& state)
{
    for (auto _ : state)
    {
        std::string hello = "Hello, World!";
        benchmark::DoNotOptimize(hello);
    }
}

BENCHMARK(BM_HelloWorld);

BENCHMARK_MAIN();

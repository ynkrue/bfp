# Timeline

```{plantuml}
@startgantt
project starts 2025-10-13
-- Planning --
[Project Specification] as [PS] lasts 15 days
[Reading Existing Material] starts 2025-10-13 and lasts 10 days

-- Base Phase --
[Setting up structure] starts 2025-10-20 and lasts 7 days
[Study cuBLAS in Detail] starts 2025-10-23 and lasts 7 days
[Study BLAS in Detail] starts 2025-10-23 and lasts 7 days
[Implement quantization in FP32] starts 2025-10-23 and lasts 7 days
[Implement base operations in FP32] starts 2025-10-27 and lasts 15 days
[Implement Structure for Matrix Storage] starts 2025-10-30 and lasts 8 days
[Implement cuBLAS Calls] starts 2025-11-7 and lasts 7 days
[Implement BLAS Calls] starts 2025-11-7 and lasts 7 days

-- Optimisation Phase --
[Update quantization for storage efficiency] starts 2025-11-14 and lasts 7 days
[Find and apply diverse optimizations] starts 2025-11-14 and lasts 14 days
[Implement convenience functions] starts 2025-11-14 and lasts 14 days

-- Polishing Phase --
[Polish library] starts 2025-11-28 and lasts 14 days
[optional: additional functionality] starts 2025-11-28 and lasts 14 days

-- Benchmarking --
[Setting up base] starts 2025-10-20 and lasts 7 days
[Benchmark base FP32 operations (scalar)] starts 2025-11-7 and lasts 7 days
[Benchmark in support of optimisation] starts 2025-11-17 and lasts 14 days
[Benchmark Matrix and Vector functions] starts 2025-11-21 and lasts 10 days
[optional: benchmark with MPI program] starts 2025-12-1 and lasts 7 days
[Benchmark remaining functionality] starts 2025-12-1 and lasts 7 days

-- Presentation --
[Prepare Midterm Presentation] starts 2025-11-13 and lasts 7 days
[Midterm Presentation Done] happens 2025-11-21
[Prepare Final Presentation] lasts 7 days and starts 2025-12-8
[Final Presentation] lasts 4 days and starts 2025-12-15

-- Reports --
[Setting up documentation] starts 2025-10-20 and lasts 7 days
[Report Base FP32 operations] starts 2025-11-21 and lasts 7 days
[Report Base Matrix Vector] starts 2025-11-28 and lasts 7 days
[Report Rest Functionality] starts 2025-12-05 and lasts 7 days
[Report Introduction, Conclusion, etc.] starts 2025-12-12 and lasts 7 days
[Report Rework] starts 2025-12-19 and lasts 5 days
[Report Finished] happens 2026-01-09
@endgantt

```

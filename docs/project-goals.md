---
colorlinks: true
linkcolor: blue
urlcolor: blue
geometry: "margin=2cm"
fontsize: 12pt
---


# Project Goals
## General Description
We want to implement a C++ libary for floating point numbers bundled in blocks,
with a shared scaling factor. In the OCP MX
[Specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)
types with blocks of lengh 32 are defined, which requires CUDA compute
capability 10.0 for hardware support. 1D blocks of 128 or 2D blocks of 128x128
elements enjoy hardware support from compute capability 9.0 onwards. 

See [cuBLAS Docs 3.1.4](https://docs.nvidia.com/cuda/cublas/index.html#narrow-precision-data-types)
for a more detailed overview of types supported in CuBLAS.

As we have access to GPUs with compute capabilitiy 9.0, we would like to focus
on the types supported on them.

### Base Types
- implement 128-element 2D blocks of 8 bit floats (1 bit sign, 4 bit exponent,
  3 bit mantissa) along with a scaling factor of 32 bit float for scaling the
  block. This is a type supported by compute capability 9.0
- implement 128x128-element 2D blocks
- the size of the blocks and scaling factors shall be a template parameter

### Derived Types
- implement the possibility to create vectors or matricies of sizes that are a
  multiple of the base type above.

### Calculation
Calculations should be able to be done in any of these two ways:

- "simulated 8 bit floating point", where default float32 operations are used
  for calculations, doing calculation with Blas on CPU or on GPU where
  applicable
- cuBLAS functionalities for 8 bit floats directly

### Implemented operations and functions Most basic math C++ operators should
be overloaded; Supporting both the operation on block and (potentially much
less efficient) operation on single block elements.

- +, -, +=, -=
- \*, /, \*=, /=

Additional functions should be also aviable:

- Dot products between vectors
- Mat-Vec-Mul
- Mat-Mat-Mul
- Quantification, conversion from and to default FP types


### Benchmarking Compare performance and numerical error against in problems
such as Matrix-Matrix-Multiplication in the following:
- BLAS for default float64 and float32 vs BlockFP
- "simulated floating points" vs using cuBLAS

Compare performance and numerical error of all operations (Microbenchmarking)
between simulated, default F32, and optimised cuBLAS implementation



## Extension

Things that could additonally be done if there is time for it, but are not core
goals:

- additionally implement types from the OCP MX Specification, that use
  32-element blocks
- allow Vectors and matricies of any size, using automattic padding
- compare performance of different types, eg FP8 and FP4
- alternative quantisation functions
- advanced requantisation logic, only rescale after multiple operations
- Operations that only make sense on single block elements, and that are not
  efficient there: \>, \>=, <, >=, ==, <=>
- IO stream operations <<, >>, mostly usefull for debugging



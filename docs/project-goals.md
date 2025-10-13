# Project Goals
## General Description
We want to implement a C++ libary for OCP MX floats. [Specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)
The things in a Goals subsection are things we want to reach, thing in extension subsections are things that yould potentiall added.


## MX FP Base Types
### Goals
- implement at least one of the FP8 types listed in the OCP MX specification should be fully implemented
### Extension 
- implement additional types from the OCP MX Specification
- implement types that do not adhere to the OCP specification. Possibility: type that is only tensor wide scaled, not in blocks of 32.

## Derived Types
### Goals
Implment the following types derived from the base types above:
- scaled block of FP, just as in the OCP specification
- higher dimensional objects such as Matrix and Tensors, using templates for compile-time optimisations

## Base operations and functions
### Goals
Most basic math C++ operators should be overloaded; Supporting both the operation on block and (potentially much less efficient) operation on single block elements.
- +, -, +=, -=
- \*, /, \*=, /=
Additional functions should be also aviable:
- Dot products according to [Specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)
- Conversion according to specification
Operations that only make sense on single block elements:
- \>, \>=, <, >=, ==, <=>
### Extension
- alternative conversion functions
- IO stream <<, >>, mostly usefull for debugging
- opitmised operations between derived types, eg Mat-Vec-Mul

## Implmentation
### Goals
- Support a "simulated operation" implementation where default float32 operations are used for calculations, doing calculation with Blas on CPU or on GPU where applicable
- Support an implmentation using matching cuBLAS functionalities [cuBLAS Docs 3.1.4](https://docs.nvidia.com/cuda/cublas/index.html#narrow-precision-data-types)

## Benchmarking
### Goals
- create python bindings for use in NPBench
- compare performance of different implmentations of MXFPs, in particular performance dpendence on data layout (Structure of arrays SoA vs Array of structions Aos)
Compare performance and numerical error against in problems such as Matrix-Matrix-Multiplication in the following:
- BLAS for default float64 and float32
- Simulated OCP MX FP
- OCP MX FP using cuBLAS

### Extension
- compare performance of different types, eg FP8 and FP4

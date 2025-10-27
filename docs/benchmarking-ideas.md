# Benchmarking Ideas
## Micro-Benchmarks
I would suggest that we use [google benchmark](https://github.com/google/benchmark) 
to implement all of our micro-benchmarks. These will use the high level
interface of the C++ i.e. using the `+=`, `*`, etc. operators.

### Many 'Small' Block Operations 
One benchmark could be how well the library accelerate a block sparse matrix
where each block has a similar scale. Such matrices can arise in DG-FEM since
the inner products of the orthogonal polynomials are usually of a similar
order. 

The benchmark would construct a sparse matrix from a very high order DG-FEM
problem and then run an iterative solver. Behind the scenes this would use the
`gemv` implementation concurrently on each block and then combine the results.
As a baseline our implementation could be compared to a iterative solve using
`cuSPARSE` with the `BSR` (Block Sparse Row) format.

## MPI Benchmarks
Since block floats compress the data it would be interesting to see how this
affects the communication overhead on multiple nodes when doing big operations
like `gemm` and how they compare to "state of the art" implementations from a
library like PETSc. For this benchmark to make sense the problem would have to
be large enough such that the communication overhead is significant.

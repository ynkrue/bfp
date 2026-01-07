# DPHPC Project Block Floating Point

## Documentation

To build the Read the Docs documentation:

1. Install the required Python packages:

```bash
pip install -r docs/requirements.txt
```

2. Reconfigure CMake to ensure the target is available:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release .
```

3. Build the documentation:

```bash
cmake --build build --target readTheDocs
```

The documentation can then be accessed at:

```
build/docs/readTheDocs/index.html
```

## Benchmarking Guide (GPU)

For GPU Benchmarking, consult the file ```test/CudaTensorBench.cpp```. In that file one can set:

1. Benchmarking Ranges for both Dot and MatVec

2. Register Benchmarks for Kernels

```ctrl+f``` "Hint" in ```test/CudaTensorBench.cpp``` to find out where.

This gets built to TODO


## Adding another Kernel (GPU)

To add another GPU kernel, do the following:

1. Cerate a header file in ```cuda/include/bfp/cu/kernel/Your_Kernel.h```
and a source file in ```cuda/src/kernel/Your_Kernel.cu```. You may split your kernel into different
source files. Take a look at any header file in ```cuda/include/bfp/cu/kernel/``` for details on what functions your kernel should include. 

2. Potentially add your own constants to ```cuda/include/bfp/cu/Config.h```

3. Open ```include/bfp/tensor/BlockOperations.h```. (Tl;dr: ```ctrl+f``` "Hint") Add you Kernel to the enum KernelMode and the function ```createBlockKernel()``` where the other kernels are already added.


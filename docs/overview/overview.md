# Project Overview

The DPHPC Block Floating Point (BFP) project provides a C++ and CUDA library
that stores tensors in block-quantised formats inspired by the OCP MX
specification. Each block of elements shares scaling metadata so that the
library can balance numerical precision with memory bandwidth on modern GPUs.

This documentation is organised into three tracks:

- **Overview** highlights the project motivation and the concrete goals the
  library must achieve.
- **Architecture** explains how the software is structured from scalar types up
  to linear algebra backends, including diagrams and implementation phases.
- **Reference** collects definitions and background material on block floating
  point arithmetic.

If you are new to the project, read this overview followed by the project
goals. The architecture section is intended for contributors implementing or
reviewing the library, while the reference section captures reusable technical
context.

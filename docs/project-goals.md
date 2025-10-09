# Project Goals
## General Description
We want to implement a C++ libary for OCP MX floats. [Specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)
At least one of the FP8 types listed in the standard should be fully implemented, with the potential of additional types.

## Implementated operations and functions
Most basic math C++ operators should be overloaded; Supporting both the operation on block and (potentially much less efficient) operation on single block elements.
- +, -, +=, -=
- *, /, *=, /=

Additional functions should be also aviable:
- Dot products according to [Specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)
- Conversion according to specification, with potential alternative algorithms aviable

Operations that only make sense on single block elements:
- >, >=, <, >=, ==, <=>

The following operations could potentially also be overloaded for debugging purposes:
- IO stream <<, >>


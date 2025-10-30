# Memory<T>

To model memory, the template `Memory<T>` is defined, it represents a raw
pointer to data on the CPU or the GPU and additionally holds ownership
information. Curcually maintaing the ownership flags is **left to the user** of
a `Memory<T>` object.

Currently there are two types of memory that are supported `DEVICE` and `HOST`,
where `DEVICE` is only available if `BFP_CUDA_ENABLED` is true. The memory type 
can be querried using the `memType()` method.

## Ownership
There should always only be a **single** *owner* of a region of memory. This
owner is resposible for freeing the memory or transfering the ownership to
someone else. This means that instances of `Memory<T>` that *only reference*
the data, might become invalid because the owner freed or reallocated the
memory, thus the user of `Memory<T>` objects is resposible to make sure that
the underlying data hasn't been deleted or moved before accessing it.

### Rule of 5
Even though Memory implements move and copy operators, they *painly copy* the
flags, and in the case of a move invalidate the *moved from* object with
`reset()`. However just like for a C-style pointer if you overwrite a
`Memory<T>` object with a different value, it's underlying data will **not be
freed**. To make it even more clear consider the following non-example that
demonstrates what can go wrong:
```c++
Memory<float> buff1 = Memory<float>::alloc(10); // ptr1
Memory<float> buff2 = Memory<float>::alloc(12); // ptr2

buff2 = buff1; // Memory leak we can't free ptr2 anymore

// Now there are 2 owners of ptr1

buff2.free();
buff1.free(); // double free of ptr1
```
instead we have to maintain the flags and should use the corresponding helper
methods as follows:
```c++
Memory<float> buff1 = Memory<float>::alloc(10); // ptr1
Memory<float> buff2 = Memory<float>::alloc(12); // ptr2

buff2.free();              // free ptr2
buff2 = buff1.makeAlias(); // buff1 still owns ptr1

buff2.free(); // nop since buff2 only references ptr1
buff1.free(); // frees ptr1
```

The reason why RAII can't be implemented in this case is the choice between
`free` and `freeAsync`, if the memory is still beeing used by cuda in a
different stream and the `Memory<T>` object gets destructed the `cudaFreeAsync`
call has to be issued to the correct stream, only the user of the instance has
this information.

### Helper Functions


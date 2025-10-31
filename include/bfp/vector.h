#pragma once

#include "bfp/memory.h"
#include "bfp/kernel/kernel-base.h"
#include "bfp/kernel/cblas-kernel.h"
#include <complex>

namespace bfp
{
    template<typename T>
    class Vector
    {
    public:
        ~Vector()
        {
            this->free();
        }

        Vector(size_t size_, MemoryType memType = MemoryType::HOST): mem(Memory<T>::alloc(size_, memType)),
                                                                     stride(1),
                                                                     numElems(size_)

        {
        }

        Vector(const Vector<T>& other)
            : mem(Memory<T>::alloc(other.size(), other.getMemType())),
              stride(1),
              numElems(other.size())
        {
            CBlasOps<T>::copy(size(), other.data(), other.getStride(), data(), getStride());
        }

        Vector(Vector<T>&& other) noexcept: mem(std::move(other.mem)),
                                            stride(other.getStride()),
                                            numElems(other.size())
        {
            other.numElems = 0;
            other.stride = 0;
        }

        // avoid issues with reallocating unowned memory
        Vector<T>& operator=(const Vector& other) = delete;

        Vector<T>& operator=(Vector&& other) noexcept
        {
            mem.free();

            numElems = other.size();
            stride = other.getStride();
            mem = std::move(other.mem);

            other.numElems = 0;
            other.stride = 0;

            return *this;
        }

        void scale();
        void saxpy();

        T& operator[](size_t i)
        {
            return mem[i];
        }

        const T& operator[](size_t i) const
        {
            return mem[i];
        }

        void free()
        {
            mem.free();
        }

        void freeAsync(Handler& handler)
        {
            mem.freeAsync(handler);
        }

        size_t size() const
        {
            return numElems;
        }

        size_t getStride() const
        {
            return stride;
        }

        T* data()
        {
            return mem;
        }

        const T* data() const
        {
            return mem;
        }

        Memory<T> memoryRef()
        {
            return mem.makeAlias();
        }

        Memory<const T> memoryRef() const
        {
            return mem.makeAlias();
        }

        MemoryType getMemType() const
        {
            return mem.memType();
        }

    private:
        Memory<T> mem;
        size_t stride;
        size_t numElems;
    };

    extern template class Vector<float>;
    extern template class Vector<double>;
    extern template class Vector<std::complex<float>>;
    extern template class Vector<std::complex<double>>;
}

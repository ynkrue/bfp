#pragma once

#include <cassert>
#include <algorithm>
#include <initializer_list>
#include <utility>

#include "bfp/Memory.h"
#include "bfp/kernel/CBlasKernel.h"
#include "bfp/utils.h"

#if BFP_CUDA_ENABLED
#include "bfp/cu/kernel/CuBlasKernel.h"
#endif

namespace bfp
{

    template<typename T = float>
    class Vector
    {
        std::size_t length;
        bfp::Memory<T> storage;

        // Memory can either be owned, in which case this object is responsibe for it, or not owned and just be accesed by a pointer.

    public:
        // ===== Constructors =====
        constexpr Vector();
        explicit constexpr Vector(std::size_t length, bfp::MemoryType memType = bfp::MemoryType::HOST);     // allocate new memory
        constexpr Vector(std::size_t length, T* external, bfp::MemoryType memType = bfp::MemoryType::HOST); // alias external
        constexpr Vector(std::initializer_list<T> init);                                                    // alloc + copy

        template<std::size_t N>
        constexpr Vector(const T (&arr)[N]); // alloc + copy

        constexpr Vector& operator=(T* external) noexcept;
        constexpr Vector& operator=(std::initializer_list<T> init) noexcept;

        template<std::size_t N>
        constexpr Vector& operator=(const T (&arr)[N]) noexcept;

        explicit constexpr Vector(const bfp::Memory<T>& mem); // alias (non-owning)
        explicit constexpr Vector(bfp::Memory<T>&& mem);      // move (owning)

        // Copy (alias, non-owning)
        constexpr Vector(const Vector& other);
        constexpr Vector& operator=(const Vector& other);

        // Move semantics
        constexpr Vector(Vector&& other) noexcept;
        constexpr Vector& operator=(Vector&& other) noexcept;

        ~Vector();

        // ===== Accessors =====
        constexpr T* data() noexcept;
        constexpr const T* data() const noexcept;
        constexpr std::size_t size() const noexcept;

        MemoryType memType() const noexcept;

        constexpr void setSize(std::size_t newLength) noexcept;

        // ===== Operators =====
        constexpr T& operator[](std::size_t i) noexcept;
        constexpr const T& operator[](std::size_t i) const noexcept;

        // ===== Dot product =====
        constexpr T dot(const Vector<T>& other) const noexcept;
        template<typename U>
        constexpr T dot_naive(const Vector<U>& other) const noexcept;

        // ===== Functions =====
        constexpr void setZero() noexcept;
        constexpr void setValue(const T& value) noexcept;
    };

    // ===================== Implementation =====================

    template<typename T>
    constexpr Vector<T>::Vector()
        : length(0), storage(bfp::Memory<T>::null(bfp::MemoryType::HOST))
    {
    }

    template<typename T>
    constexpr Vector<T>::Vector(std::size_t length, bfp::MemoryType memType)
        : length(length),
          storage(bfp::Memory<T>::alloc(length, memType))
    {
    }

    template<typename T>
    constexpr Vector<T>::Vector(std::size_t length, T* external, bfp::MemoryType memType)
        : length(length),
          storage(bfp::Memory<T>::wrap(external, length, false, memType))
    {
        assert(external != nullptr);
    }

    template<typename T>
    constexpr Vector<T>::Vector(std::initializer_list<T> init)
        : Vector(init.size())
    {
        std::copy(init.begin(), init.end(), storage.ptr());
    }

    template<typename T>
    template<std::size_t N>
    constexpr Vector<T>::Vector(const T (&arr)[N])
        : Vector(N)
    {
        std::copy_n(arr, N, storage.ptr());
    }

    template<typename T>
    constexpr Vector<T>& Vector<T>::operator=(T* external) noexcept
    {
        assert(external != nullptr);
        assert(length > 0);
        std::copy_n(external, length, storage.ptr());
        return *this;
    }

    template<typename T>
    constexpr Vector<T>& Vector<T>::operator=(std::initializer_list<T> init) noexcept
    {
        assert(init.size() == length);
        std::copy(init.begin(), init.end(), storage.ptr());
        return *this;
    }

    template<typename T>
    template<std::size_t N>
    constexpr Vector<T>& Vector<T>::operator=(const T (&arr)[N]) noexcept
    {
        assert(N == length);
        std::copy_n(arr, N, storage.ptr());
        return *this;
    }

    // Construct from const Memory -> alias (non-owning)
    template<typename T>
    constexpr Vector<T>::Vector(const bfp::Memory<T>& mem)
        : length(mem.capacity()),
          storage(mem.makeAlias(0, mem.capacity()))
    {
    }

    // Construct from rvalue Memory -> move (owning)
    template<typename T>
    constexpr Vector<T>::Vector(bfp::Memory<T>&& mem)
        : length(mem.capacity()),
          storage(std::move(mem))
    {
    }

    // Copy constructor -> alias (non-owning)
    template<typename T>
    constexpr Vector<T>::Vector(const Vector& other)
        : length(other.length),
          storage(other.storage.makeAlias(0, other.length))
    {
    }

    template<typename T>
    constexpr Vector<T>& Vector<T>::operator=(const Vector& other)
    {
        if (this != &other)
        {
            storage.free();
            length = other.length;
            storage = other.storage.makeAlias(0, other.length);
        }
        return *this;
    }

    // Move constructor
    template<typename T>
    constexpr Vector<T>::Vector(Vector&& other) noexcept
        : length(other.length),
          storage(std::move(other.storage))
    {
        other.length = 0;
        other.storage = bfp::Memory<T>::null(storage.memType());
    }

    // Move assignment
    template<typename T>
    constexpr Vector<T>& Vector<T>::operator=(Vector&& other) noexcept
    {
        if (this != &other)
        {
            storage.free();
            length = other.length;
            storage = std::move(other.storage);

            other.length = 0;
            other.storage = bfp::Memory<T>::null(storage.memType());
        }
        return *this;
    }

    template<typename T>
    Vector<T>::~Vector() { storage.free(); }

    // ===== Accessors =====
    template<typename T>
    constexpr T* Vector<T>::data() noexcept { return storage.ptr(); }

    template<typename T>
    constexpr const T* Vector<T>::data() const noexcept { return storage.ptr(); }

    template<typename T>
    constexpr std::size_t Vector<T>::size() const noexcept { return length; }

    template<typename T>
    MemoryType Vector<T>::memType() const noexcept { return storage.memType(); };

    template<typename T>
    constexpr void Vector<T>::setSize(std::size_t newLength) noexcept
    {
        length = newLength;
        auto type = storage.memType();
        storage.free();
        storage = bfp::Memory<T>::alloc(newLength, type);
    }

    // ===== Operators =====
    template<typename T>
    constexpr T& Vector<T>::operator[](std::size_t i) noexcept
    {
        assert(i < length);
        return storage[i];
    }

    template<typename T>
    constexpr const T& Vector<T>::operator[](std::size_t i) const noexcept
    {
        assert(i < length);
        return storage[i];
    }

    // ===== Dot products =====
    template<typename T>
    constexpr T Vector<T>::dot(const Vector<T>& other) const noexcept
    {
        assert(length == other.size());

        T result;

        // TODO: to be called via Handler
#if BFP_CUDA_ENABLED
        if (storage.memType() == MemoryType::DEVICE)
        {
            cu::kernel::CuBlasKernel<T> kernel;
            cublasHandle_t handle{};
            BFP_CUBLAS_CHECK(cublasCreate(&handle));
            kernel.setContext(handle);

            kernel.dot(length,
                       storage.ptr(), 1,
                       other.storage.ptr(), 1,
                       &result);

            BFP_CUBLAS_CHECK(cublasDestroy(handle));
        }
        else
#endif
        {
            kernel::CBlasKernel<T> kernel;

            kernel.dot(length,
                       storage.ptr(), 1,
                       other.storage.ptr(), 1,
                       &result);
        }

        return result;
    }

    // ===== Functions =====
    template<typename T>
    constexpr void Vector<T>::setZero() noexcept
    {
        std::fill_n(data(), length, T{});
    }

    template<typename T>
    constexpr void Vector<T>::setValue(const T& value) noexcept
    {
        std::fill_n(data(), length, value);
    }

} // namespace bfp

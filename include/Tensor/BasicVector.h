#pragma once
#include <vector>
#include <memory>

#include <cblas.h>
#include "bfp/memory.h"

namespace Tensor
{

    // TODO: Also needs a move construcor, that allows to transfer a pointer whose storage is not owned by vecotr itself, but whose space is deconstructed once Vecotr is deconstructed

    // Vector has two options: holding an array (owning) or a pointer to an array (not owning)

    // ===================== Declaration =====================

    template<int Length, typename T = float>
    class Vector
    {
        bfp::Memory<T> storage;

    public:
        // ===== Constructors =====
        constexpr Vector();                                                             // allocate new memory
        constexpr Vector(T* external, bfp::MemoryType memType = bfp::MemoryType::HOST); // alias
        constexpr Vector(std::initializer_list<T> init);                                // alloc + copy

        template<std::size_t N>
        constexpr Vector(const T (&arr)[N]);                  // alloc + copy
        explicit constexpr Vector(const bfp::Memory<T>& mem); // alias (non-owning)
        explicit constexpr Vector(bfp::Memory<T>&& mem);      // move (owning)

        // Copy other vector (shallow, alias)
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

        // ===== Operators =====
        constexpr T& operator[](std::size_t i) noexcept;
        constexpr const T& operator[](std::size_t i) const noexcept;

        // ===== Dot product =====
        template<typename U>
        constexpr T dot(const Vector<Length, U>& other) const noexcept;
        template<typename U>
        constexpr T dot_naive(const Vector<Length, U>& other) const noexcept;

        // ===== Functions =====
        constexpr void setZero() noexcept;
        constexpr void setValue(const T& value) noexcept;

        // ===== Memory access =====
        bfp::Memory<T>& getMemory() noexcept;
        const bfp::Memory<T>& getMemory() const noexcept;
    };

    // ===== Constructors =====
    template<int Length, typename T>
    constexpr Vector<Length, T>::Vector()
        : storage(bfp::Memory<T>::alloc(static_cast<size_t>(Length), bfp::MemoryType::HOST))
    {
    }

    template<int Length, typename T>
    constexpr Vector<Length, T>::Vector(T* external, bfp::MemoryType memType)
        : storage(bfp::Memory<T>::wrap(external, static_cast<size_t>(Length), false, memType))
    {
        assert(external != nullptr);
    }

    template<int Length, typename T>
    constexpr Vector<Length, T>::Vector(std::initializer_list<T> init)
        : Vector()
    {
        assert(init.size() == static_cast<size_t>(Length));
        std::copy(init.begin(), init.end(), storage.ptr());
    }

    template<int Length, typename T>
    template<std::size_t N>
    constexpr Vector<Length, T>::Vector(const T (&arr)[N])
        : Vector()
    {
        static_assert(N == static_cast<size_t>(Length), "Array length must match Vector length");
        std::copy_n(arr, Length, storage.ptr());
    }

    // Construct from const Memory -> alias (non-owning)
    template<int Length, typename T>
    constexpr Vector<Length, T>::Vector(const bfp::Memory<T>& mem)
        : storage(mem.makeAlias(0, static_cast<size_t>(Length)))
    {
        assert(mem.capacity() == static_cast<size_t>(Length));
    }

    // Construct from rvalue Memory -> move (take ownership)
    template<int Length, typename T>
    constexpr Vector<Length, T>::Vector(bfp::Memory<T>&& mem)
        : storage(std::move(mem))
    {
        assert(storage.capacity() == static_cast<size_t>(Length));
    }

    // Copy constructor
    template<int Length, typename T>
    constexpr Vector<Length, T>::Vector(const Vector& other)
        : storage(other.storage.makeAlias(0, static_cast<size_t>(Length))) // alias memory
    {
    }

    template<int Length, typename T>
    constexpr Vector<Length, T>& Vector<Length, T>::operator=(const Vector& other)
    {
        if (this != &other)
        {
            storage.free();                                                    // free owned memory if any
            storage = other.storage.makeAlias(0, static_cast<size_t>(Length)); // alias memory
        }
        return *this;
    }

    // Move constructor
    template<int Length, typename T>
    constexpr Vector<Length, T>::Vector(Vector&& other) noexcept
        : storage(std::move(other.storage))
    {
        other.storage = bfp::Memory<T>::null(other.storage.memType());
    }

    // Move assignment
    template<int Length, typename T>
    constexpr Vector<Length, T>& Vector<Length, T>::operator=(Vector&& other) noexcept
    {
        if (this != &other)
        {
            storage.free();
            storage = std::move(other.storage);
            other.storage = bfp::Memory<T>::null(other.storage.memType());
        }
        return *this;
    }

    // Destructor
    template<int Length, typename T>
    Vector<Length, T>::~Vector() { storage.free(); }

    // ===== Accessors =====
    template<int Length, typename T>
    constexpr T* Vector<Length, T>::data() noexcept { return storage.ptr(); }

    template<int Length, typename T>
    constexpr const T* Vector<Length, T>::data() const noexcept { return storage.ptr(); }

    template<int Length, typename T>
    constexpr std::size_t Vector<Length, T>::size() const noexcept { return static_cast<std::size_t>(Length); }

    // ===== Operators =====
    template<int Length, typename T>
    constexpr T& Vector<Length, T>::operator[](std::size_t i) noexcept { return storage[i]; }

    template<int Length, typename T>
    constexpr const T& Vector<Length, T>::operator[](std::size_t i) const noexcept { return storage[i]; }

    // ===== Dot products =====
    template<int Length, typename T>
    template<typename U>
    constexpr T Vector<Length, T>::dot(const Vector<Length, U>& other) const noexcept
    {
        if constexpr (std::is_same_v<T, float> && std::is_same_v<U, float>)
            return cblas_sdot(Length, data(), 1, other.data(), 1);
        else
        {
            static_assert(std::is_same_v<T, float> && std::is_same_v<U, float>,
                          "dot() only implemented for float vectors");
            return T{};
        }
    }

    template<int Length, typename T>
    template<typename U>
    constexpr T Vector<Length, T>::dot_naive(const Vector<Length, U>& other) const noexcept
    {
        T result = T{};
        for (int i = 0; i < Length; ++i)
            result += static_cast<T>(data()[i]) * static_cast<T>(other.data()[i]);
        return result;
    }

    // ===== Functions =====
    template<int Length, typename T>
    constexpr void Vector<Length, T>::setZero() noexcept { std::fill_n(data(), Length, T{}); }

    template<int Length, typename T>
    constexpr void Vector<Length, T>::setValue(const T& value) noexcept { std::fill_n(data(), Length, value); }

    // ===== Memory access =====
    template<int Length, typename T>
    bfp::Memory<T>& Vector<Length, T>::getMemory() noexcept { return storage; }

    template<int Length, typename T>
    const bfp::Memory<T>& Vector<Length, T>::getMemory() const noexcept { return storage; }

}

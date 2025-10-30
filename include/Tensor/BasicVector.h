#pragma once
#include <vector>
#include <memory>

namespace Tensor
{

    // TODO: Also needs a move construcor, that allows to transfer a pointer whose storage is not owned by vecotr itself, but whose space is deconstructed once Vecotr is deconstructed

    // Vecotr has two options: holding an array (owning) or a pointer to an array (not owning)

    template<int Length, typename T=float, bool Owning = true>
    class Vector
    {
        std::conditional_t<Owning, T[Length], T*> storage;

    public:
        // ===== Constructors =====
        constexpr inline Vector() noexcept
            requires(Owning)
        = default;

        constexpr inline Vector(T* external) noexcept
            requires(!Owning)
            : storage(external)
        {
        }

        constexpr inline Vector(std::initializer_list<T> init) noexcept
            requires(Owning)
        {
            std::copy(init.begin(), init.end(), storage);
        }

        template<std::size_t N>
        constexpr inline Vector(const T (&arr)[N]) noexcept
            requires(Owning && N == Length)
        {
            std::copy_n(arr, Length, storage);
        }

        // ===== Accessors =====
        constexpr inline T* data() noexcept { return storage; }
        constexpr inline const T* data() const noexcept { return storage; }
        constexpr inline std::size_t size() const noexcept { return Length; }

        // ===== Operators =====
        constexpr inline T& operator[](std::size_t i) noexcept { return storage[i]; }
        constexpr inline const T& operator[](std::size_t i) const noexcept { return storage[i]; }

        // ===== Functions =====
        constexpr inline void setZero() noexcept { std::fill_n(data(), Length, T{}); }
        constexpr inline void setValue(const T& value) noexcept { std::fill_n(data(), Length, value); }
    };

    // ===== Deduction guides =====
    template<int Length, typename T>
    Vector(std::initializer_list<T>) -> Vector<Length, T, true>;
    template<int Length, typename T>
    Vector(T*) -> Vector<Length, T, false>;
    // Deduction guide for fixed-size C arrays
    template<int Length, typename T, std::size_t N>
    Vector(const T (&)[N]) -> Vector<Length, T, true>;
    // Deduction guide: deduce type from initializer list

}

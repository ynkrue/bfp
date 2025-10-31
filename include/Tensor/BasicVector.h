#pragma once
#include <vector>
#include <memory>

#include <cblas.h>

namespace Tensor
{

    // TODO: Also needs a move construcor, that allows to transfer a pointer whose storage is not owned by vecotr itself, but whose space is deconstructed once Vecotr is deconstructed

    // Vecotr has two options: holding an array (owning) or a pointer to an array (not owning)

    // ===================== Declaration =====================

    template<int Length, typename T = float, bool Owning = true>
    class Vector
    {
        std::conditional_t<Owning, T[Length], T*> storage;

    public:
        // ===== Constructors =====
        constexpr inline Vector() noexcept
            requires(Owning);
        constexpr inline Vector(T* external) noexcept
            requires(!Owning);
        constexpr inline Vector(std::initializer_list<T> init) noexcept
            requires(Owning);

        template<std::size_t N>
        constexpr inline Vector(const T (&arr)[N]) noexcept
            requires(Owning && N == Length);

        // ===== Accessors =====
        constexpr inline T* data() noexcept;
        constexpr inline const T* data() const noexcept;
        constexpr inline std::size_t size() const noexcept;

        // ===== Operators =====
        constexpr inline T& operator[](std::size_t i) noexcept;
        constexpr inline const T& operator[](std::size_t i) const noexcept;

        // ===== Dot product =====
        template<typename U, bool Owning2>
        constexpr T dot(const Vector<Length, U, Owning2>& other) const noexcept;
        template<typename U, bool Owning2>
        constexpr T dot_naive(const Vector<Length, U, Owning2>& other) const noexcept;

        // ===== Functions =====
        constexpr inline void setZero() noexcept;
        constexpr inline void setValue(const T& value) noexcept;
    };

    // ===== Deduction guides =====
    template<int Length, typename T>
    Vector(std::initializer_list<T>) -> Vector<Length, T, true>;

    template<int Length, typename T>
    Vector(T*) -> Vector<Length, T, false>;

    template<int Length, typename T, std::size_t N>
    Vector(const T (&)[N]) -> Vector<Length, T, true>;

    // ===================== Definitions =====================

    // --- Constructors ---

    template<int Length, typename T, bool Owning>
    constexpr inline Vector<Length, T, Owning>::Vector() noexcept
        requires(Owning)
    = default;

    template<int Length, typename T, bool Owning>
    constexpr inline Vector<Length, T, Owning>::Vector(T* external) noexcept
        requires(!Owning)
        : storage(external)
    {
    }

    template<int Length, typename T, bool Owning>
    constexpr inline Vector<Length, T, Owning>::Vector(std::initializer_list<T> init) noexcept
        requires(Owning)
    {
        std::copy(init.begin(), init.end(), storage);
    }

    template<int Length, typename T, bool Owning>
    template<std::size_t N>
    constexpr inline Vector<Length, T, Owning>::Vector(const T (&arr)[N]) noexcept
        requires(Owning && N == Length)
    {
        std::copy_n(arr, Length, storage);
    }

    // --- Accessors ---

    template<int Length, typename T, bool Owning>
    constexpr inline T* Vector<Length, T, Owning>::data() noexcept
    {
        return storage;
    }

    template<int Length, typename T, bool Owning>
    constexpr inline const T* Vector<Length, T, Owning>::data() const noexcept
    {
        return storage;
    }

    template<int Length, typename T, bool Owning>
    constexpr inline std::size_t Vector<Length, T, Owning>::size() const noexcept
    {
        return Length;
    }

    // --- Operators ---

    template<int Length, typename T, bool Owning>
    constexpr inline T& Vector<Length, T, Owning>::operator[](std::size_t i) noexcept
    {
        return storage[i];
    }

    template<int Length, typename T, bool Owning>
    constexpr inline const T& Vector<Length, T, Owning>::operator[](std::size_t i) const noexcept
    {
        return storage[i];
    }

    template<int Length, typename T, bool Owning>
    template<typename U, bool Owning2>
    constexpr T Vector<Length, T, Owning>::dot(const Vector<Length, U, Owning2>& other) const noexcept
    {
        if constexpr (std::is_same_v<T, float> && std::is_same_v<U, float>)
        {
            return cblas_sdot(Length, data(), 1, other.data(), 1);
        }
        else
        {
            static_assert(std::is_same_v<T, float> && std::is_same_v<U, float>,
                          "dot() is only implemented for Vector<float> types (both must be float).");
            return 0.0f; // unreachable
        }
    }

    template<int Length, typename T, bool Owning>
    template<typename U, bool Owning2>
    constexpr T Vector<Length, T, Owning>::dot_naive(const Vector<Length, U, Owning2>& other) const noexcept
    {
        if constexpr (std::is_same_v<T, float> && std::is_same_v<U, float>)
        {
            float result = 0.;
            for (int i = 0; i < Length; ++i)
            {
	      result += data()[i] * other.data()[i];
            }
            return result;
        }
    }
  

    // --- Functions ---
    template<int Length, typename T, bool Owning>
    constexpr inline void Vector<Length, T, Owning>::setZero() noexcept
    {
        std::fill_n(data(), Length, T{});
    }

    template<int Length, typename T, bool Owning>
    constexpr inline void Vector<Length, T, Owning>::setValue(const T& value) noexcept
    {
        std::fill_n(data(), Length, value);
    }
}

#pragma once
#include <vector>
#include <memory>

namespace Tensor
{

    // Matrix has two options: holding an array (owning) or a pointer to an array (not owning)

    // Carefull: Matrix is in collum major and not usual row major like c++ usually is.

    template<int Rows, int Cols, typename T = float, bool Owning = true>
    class Matrix
    {
        std::conditional_t<Owning, T[Rows * Cols], T*> storage;

    public:
        // ===== Constructors =====
        constexpr inline Matrix() noexcept
            requires(Owning);
        constexpr inline Matrix(T* external) noexcept
            requires(!Owning);
        constexpr inline Matrix(std::initializer_list<T> init) noexcept
            requires(Owning);
        constexpr inline Matrix(std::initializer_list<std::initializer_list<T>> init) noexcept
            requires(Owning);

        template<std::size_t N>
        constexpr inline Matrix(const T (&arr)[N]) noexcept
            requires(Owning && N == Rows * Cols);

        // ===== Accessors =====
        constexpr inline T* data() noexcept;
        constexpr inline const T* data() const noexcept;
        constexpr inline std::size_t size() const noexcept;
        constexpr inline std::size_t rows() const noexcept;
        constexpr inline std::size_t cols() const noexcept;

        constexpr inline T& operator()(std::size_t row, std::size_t col) noexcept;
        constexpr inline const T& operator()(std::size_t row, std::size_t col) const noexcept;

        // ===== [][] row-style access =====
        struct RowProxy
        {
            T* storage;
            std::size_t row;
            constexpr T& operator[](std::size_t col) noexcept;
            constexpr const T& operator[](std::size_t col) const noexcept;
        };

        constexpr inline RowProxy operator[](std::size_t row) noexcept;
        constexpr inline const RowProxy operator[](std::size_t row) const noexcept;

        // ===== Functions =====
        constexpr inline void setZero() noexcept;
        constexpr inline void setValue(const T& value) noexcept;
    };

    // ===== Deduction guides =====
    template<int Rows, int Cols, typename T>
    Matrix(std::initializer_list<T>) -> Matrix<Rows, Cols, T, true>;

    template<int Rows, int Cols, typename T>
    Matrix(std::initializer_list<std::initializer_list<T>>) -> Matrix<Rows, Cols, T, true>;

    template<int Rows, int Cols, typename T>
    Matrix(T*) -> Matrix<Rows, Cols, T, false>;

    template<int Rows, int Cols, typename T, std::size_t N>
    Matrix(const T (&)[N]) -> Matrix<Rows, Cols, T, true>;

    // ===================== Definitions =====================

    // --- Constructors ---

    template<int Rows, int Cols, typename T, bool Owning>
    constexpr inline Matrix<Rows, Cols, T, Owning>::Matrix() noexcept
        requires(Owning)
    = default;

    template<int Rows, int Cols, typename T, bool Owning>
    constexpr inline Matrix<Rows, Cols, T, Owning>::Matrix(T* external) noexcept
        requires(!Owning)
        : storage(external)
    {
    }

    template<int Rows, int Cols, typename T, bool Owning>
    constexpr inline Matrix<Rows, Cols, T, Owning>::Matrix(std::initializer_list<T> init) noexcept
        requires(Owning)
    {
        std::copy(init.begin(), init.end(), storage);
    }

    template<int Rows, int Cols, typename T, bool Owning>
    constexpr inline Matrix<Rows, Cols, T, Owning>::Matrix(std::initializer_list<std::initializer_list<T>> init) noexcept
        requires(Owning)
    {
        std::size_t row = 0;
        for (auto& r : init)
        {
            std::size_t col = 0;
            for (auto val : r)
            {
                storage[col * Rows + row] = val;
                ++col;
            }
            ++row;
        }
    }

    template<int Rows, int Cols, typename T, bool Owning>
    template<std::size_t N>
    constexpr inline Matrix<Rows, Cols, T, Owning>::Matrix(const T (&arr)[N]) noexcept
        requires(Owning && N == Rows * Cols)
    {
        std::copy_n(arr, Rows * Cols, storage);
    }

    // --- Accessors ---

    template<int Rows, int Cols, typename T, bool Owning>
    constexpr inline T* Matrix<Rows, Cols, T, Owning>::data() noexcept { return storage; }

    template<int Rows, int Cols, typename T, bool Owning>
    constexpr inline const T* Matrix<Rows, Cols, T, Owning>::data() const noexcept { return storage; }

    template<int Rows, int Cols, typename T, bool Owning>
    constexpr inline std::size_t Matrix<Rows, Cols, T, Owning>::size() const noexcept { return Rows * Cols; }

    template<int Rows, int Cols, typename T, bool Owning>
    constexpr inline std::size_t Matrix<Rows, Cols, T, Owning>::rows() const noexcept { return Rows; }

    template<int Rows, int Cols, typename T, bool Owning>
    constexpr inline std::size_t Matrix<Rows, Cols, T, Owning>::cols() const noexcept { return Cols; }

    template<int Rows, int Cols, typename T, bool Owning>
    constexpr inline T& Matrix<Rows, Cols, T, Owning>::operator()(std::size_t row, std::size_t col) noexcept
    {
        return storage[col * Rows + row];
    }

    template<int Rows, int Cols, typename T, bool Owning>
    constexpr inline const T& Matrix<Rows, Cols, T, Owning>::operator()(std::size_t row, std::size_t col) const noexcept
    {
        return storage[col * Rows + row];
    }

    // --- RowProxy ---

    template<int Rows, int Cols, typename T, bool Owning>
    constexpr inline T& Matrix<Rows, Cols, T, Owning>::RowProxy::operator[](std::size_t col) noexcept
    {
        return storage[col * Rows + row];
    }

    template<int Rows, int Cols, typename T, bool Owning>
    constexpr inline const T& Matrix<Rows, Cols, T, Owning>::RowProxy::operator[](std::size_t col) const noexcept
    {
        return storage[col * Rows + row];
    }

    // --- Row access operators ---

    template<int Rows, int Cols, typename T, bool Owning>
    constexpr inline typename Matrix<Rows, Cols, T, Owning>::RowProxy
    Matrix<Rows, Cols, T, Owning>::operator[](std::size_t row) noexcept
    {
        return RowProxy{storage, row};
    }

    template<int Rows, int Cols, typename T, bool Owning>
    constexpr inline const typename Matrix<Rows, Cols, T, Owning>::RowProxy
    Matrix<Rows, Cols, T, Owning>::operator[](std::size_t row) const noexcept
    {
        return RowProxy{storage, row};
    }

    // --- Functions ---

    template<int Rows, int Cols, typename T, bool Owning>
    constexpr inline void Matrix<Rows, Cols, T, Owning>::setZero() noexcept
    {
        std::fill_n(data(), Rows * Cols, T{});
    }

    template<int Rows, int Cols, typename T, bool Owning>
    constexpr inline void Matrix<Rows, Cols, T, Owning>::setValue(const T& value) noexcept
    {
        std::fill_n(data(), Rows * Cols, value);
    }

}

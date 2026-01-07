#pragma once

#include <cassert>
#include <algorithm>
#include <initializer_list>
#include <utility>

#include "bfp/Memory.h"

namespace bfp
{

    template<typename T = float>
    class Matrix
    {
        std::size_t m_rows;
        std::size_t m_cols;
        bfp::Memory<T> storage;

    public:
        // ===== Constructors =====
        constexpr Matrix() noexcept;
        constexpr Matrix(std::size_t rows, std::size_t cols, bfp::MemoryType memType = bfp::MemoryType::HOST) noexcept; // allocate new memory

        // From pointer: Dangerous but fast. Creates an alias (non owning)
        constexpr Matrix(std::size_t rows, std::size_t cols, T* external, bfp::MemoryType memType = bfp::MemoryType::HOST) noexcept;

        // From initializer list in column major. Becomes owning
        constexpr Matrix(std::size_t rows, std::size_t cols, std::initializer_list<T> init) noexcept;

        // From nested initializer list (in row major). Infer rows/cols and becomes owning
        constexpr Matrix(std::initializer_list<std::initializer_list<T>> init) noexcept;

        // From Array in column major, copies and becomes owning
        template<std::size_t N>
        constexpr Matrix(std::size_t rows, std::size_t cols, const T (&arr)[N]) noexcept; // alloc + copy

        // Assignments, will always copy the data into the memory
        constexpr Matrix& operator=(T* external) noexcept;
        constexpr Matrix& operator=(std::initializer_list<T> init) noexcept;
        constexpr Matrix& operator=(std::initializer_list<std::initializer_list<T>> init) noexcept;
        template<std::size_t N>
        constexpr Matrix& operator=(const T (&arr)[N]) noexcept;

        explicit constexpr Matrix(std::size_t rows, std::size_t cols, const bfp::Memory<T>& mem) noexcept; // alias (non-owning)
        explicit constexpr Matrix(std::size_t rows, std::size_t cols, bfp::Memory<T>&& mem) noexcept;      // move (owning)

        // Copy (alias, non-owning)
        constexpr Matrix(const Matrix& other) noexcept;
        constexpr Matrix& operator=(const Matrix& other) noexcept;

        // Move semantics
        constexpr Matrix(Matrix&& other) noexcept;
        constexpr Matrix& operator=(Matrix&& other) noexcept;

        ~Matrix();

        // ===== Accessors =====
        constexpr T* data() noexcept;
        constexpr const T* data() const noexcept;
        constexpr std::size_t size() const noexcept;
        constexpr std::size_t rows() const noexcept;
        constexpr std::size_t cols() const noexcept;

        MemoryType memType() const noexcept;
      
        constexpr void setSize(std::size_t newRows, std::size_t newCols) noexcept; // allocate new storage

        constexpr T& operator()(std::size_t row, std::size_t col) noexcept;
        constexpr const T& operator()(std::size_t row, std::size_t col) const noexcept;

        // ===== [][] row-style access =====
        struct RowProxy
        {
            T* storage;
            std::size_t row;
            std::size_t rows; // needed for column-major indexing
            constexpr T& operator[](std::size_t col) noexcept;
            constexpr const T& operator[](std::size_t col) const noexcept;
        };
        constexpr RowProxy operator[](std::size_t row) noexcept;
        constexpr const RowProxy operator[](std::size_t row) const noexcept;

        // ===== Functions =====
        constexpr void setZero() noexcept;
        constexpr void setValue(const T& value) noexcept;
    };

    // ================= Implementation =================

    template<typename T>
    constexpr Matrix<T>::Matrix() noexcept
        : m_rows(0), m_cols(0), storage(bfp::Memory<T>::null(bfp::MemoryType::HOST))
    {
    }

    template<typename T>
    constexpr Matrix<T>::Matrix(std::size_t rows, std::size_t cols,  bfp::MemoryType memType) noexcept
        : m_rows(rows),
          m_cols(cols),
          storage(bfp::Memory<T>::alloc((rows == 0 || cols == 0) ? 0 : (rows * cols), memType))
    {
    }

    template<typename T>
    constexpr Matrix<T>::Matrix(std::size_t rows, std::size_t cols, T* external, bfp::MemoryType memType) noexcept
        : m_rows(rows),
          m_cols(cols),
          storage(bfp::Memory<T>::wrap(external, rows * cols, false, memType))
    {
        assert(external != nullptr || (rows * cols == 0));
    }

    template<typename T>
    constexpr Matrix<T>::Matrix(std::size_t rows, std::size_t cols, std::initializer_list<T> init) noexcept
        : m_rows(rows),
          m_cols(cols),
          storage(bfp::Memory<T>::alloc(rows * cols, bfp::MemoryType::HOST))
    {
        assert(init.size() == rows * cols &&
               "Initializer list size must equal rows * cols");
        std::copy(init.begin(), init.end(), storage.ptr());
    }

    template<typename T>
    constexpr Matrix<T>::Matrix(std::initializer_list<std::initializer_list<T>> init) noexcept
        : m_rows(0), m_cols(0), storage(bfp::Memory<T>::null(bfp::MemoryType::HOST))
    {
        // Determine rows and columns
        m_rows = init.size(); // outer list = rows
        m_cols = 0;
        for (auto& row : init)
        {
            if (row.size() > m_cols)
                m_cols = row.size();
        }

        // Allocate storage (column-major)
        storage = bfp::Memory<T>::alloc((m_rows == 0 || m_cols == 0) ? 0 : (m_rows * m_cols), bfp::MemoryType::HOST);

        // Fill memory column-major
        std::size_t rowIndex = 0;
        for (auto& row : init)
        {
            std::size_t colIndex = 0;
            for (auto val : row)
            {
                // column-major: index = col * m_rows + row
                storage[colIndex * m_rows + rowIndex] = val;
                ++colIndex;
            }
            // Remaining columns (if inner row was shorter) are left default-initialized
            ++rowIndex;
        }
    }

    template<typename T>
    template<std::size_t N>
    constexpr Matrix<T>::Matrix(std::size_t rows, std::size_t cols, const T (&arr)[N]) noexcept
        : m_rows(rows),
          m_cols(cols),
          storage(bfp::Memory<T>::alloc(rows * cols, bfp::MemoryType::HOST))
    {
        assert(N == rows * cols &&
               "Array length must equal rows * cols");
        std::copy_n(arr, N, storage.ptr());
    }

    // ===== Assignment Operators (re-use existing matrix dimensions) =====

    template<typename T>
    constexpr Matrix<T>& Matrix<T>::operator=(T* external) noexcept
    {
        assert(external != nullptr);
        assert(m_rows * m_cols > 0);
        std::copy_n(external, m_rows * m_cols, storage.ptr());
        return *this;
    }

    template<typename T>
    constexpr Matrix<T>& Matrix<T>::operator=(std::initializer_list<T> init) noexcept
    {
        assert(init.size() == m_rows * m_cols);
        std::copy(init.begin(), init.end(), storage.ptr());
        return *this;
    }

    template<typename T>
    constexpr Matrix<T>& Matrix<T>::operator=(std::initializer_list<std::initializer_list<T>> init) noexcept
    {
        const std::size_t rows = init.size();
        assert(rows == m_rows);
        assert(rows > 0);

        const std::size_t cols = init.begin()->size();
        assert(cols == m_cols);

        std::size_t row = 0;
        for (auto& r : init)
        {
            assert(r.size() == m_cols && "All rows in initializer list must have equal length");
            std::size_t col = 0;
            for (auto val : r)
            {
                storage[col * m_rows + row] = val; // column-major
                ++col;
            }
            ++row;
        }
        return *this;
    }

    template<typename T>
    template<std::size_t N>
    constexpr Matrix<T>& Matrix<T>::operator=(const T (&arr)[N]) noexcept
    {
        assert(N == m_rows * m_cols);
        std::copy_n(arr, N, storage.ptr());
        return *this;
    }

    template<typename T>
    constexpr Matrix<T>::Matrix(std::size_t rows, std::size_t cols, const bfp::Memory<T>& mem) noexcept
        : m_rows(rows),
          m_cols(cols),
          storage(mem) // non-owning alias
    {
        assert(mem.ptr() != nullptr && "Memory must not be null");
        assert(mem.capacity() == rows * cols &&
               "Provided memory does not fit dimensions");
    }

    template<typename T>
    constexpr Matrix<T>::Matrix(std::size_t rows, std::size_t cols, bfp::Memory<T>&& mem) noexcept
        : m_rows(rows),
          m_cols(cols),
          storage(std::move(mem)) // takes ownership
    {
        assert(storage.ptr() != nullptr && "Moved memory is null");
        assert(storage.capacity() >= rows * cols &&
               "Provided memory does not fit dimensions");
    }

    // Copy constructor -> alias (non-owning)
    template<typename T>
    constexpr Matrix<T>::Matrix(const Matrix& other) noexcept
        : m_rows(other.m_rows),
          m_cols(other.m_cols),
          storage(other.storage.makeAlias(0, other.m_rows * other.m_cols))
    {
    }

    // Copy assignment -> alias (non-owning)
    template<typename T>
    constexpr Matrix<T>& Matrix<T>::operator=(const Matrix& other) noexcept
    {
        if (this != &other)
        {
            storage.free();
            m_rows = other.m_rows;
            m_cols = other.m_cols;
            storage = other.storage.makeAlias(0, other.m_rows * other.m_cols);
        }
        return *this;
    }

    // Move constructor
    template<typename T>
    constexpr Matrix<T>::Matrix(Matrix&& other) noexcept
        : m_rows(other.m_rows),
          m_cols(other.m_cols),
          storage(std::move(other.storage))
    {
        other.m_rows = 0;
        other.m_cols = 0;
        other.storage = bfp::Memory<T>::null(storage.memType());
    }

    // Move assignment
    template<typename T>
    constexpr Matrix<T>& Matrix<T>::operator=(Matrix&& other) noexcept
    {
        if (this != &other)
        {
            storage.free();
            m_rows = other.m_rows;
            m_cols = other.m_cols;
            storage = std::move(other.storage);

            other.m_rows = 0;
            other.m_cols = 0;
            other.storage = bfp::Memory<T>::null(storage.memType());
        }
        return *this;
    }

    template<typename T>
    Matrix<T>::~Matrix() { storage.free(); }

    // ===== Accessors =====
    template<typename T>
    constexpr T* Matrix<T>::data() noexcept { return storage.ptr(); }

    template<typename T>
    constexpr const T* Matrix<T>::data() const noexcept { return storage.ptr(); }

    template<typename T>
    constexpr std::size_t Matrix<T>::size() const noexcept { return m_rows * m_cols; }

    template<typename T>
    constexpr std::size_t Matrix<T>::rows() const noexcept { return m_rows; }

    template<typename T>
    constexpr std::size_t Matrix<T>::cols() const noexcept { return m_cols; }

    template<typename T>
    MemoryType Matrix<T>::memType() const noexcept { return storage.memType(); };
  
    template<typename T>
    constexpr void Matrix<T>::setSize(std::size_t newRows, std::size_t newCols) noexcept
    {
        m_rows = newRows;
        m_cols = newCols;
        auto type = storage.memType();
        storage.free();
        storage = bfp::Memory<T>::alloc((newRows == 0 || newCols == 0) ? 0 : (newRows * newCols), type);
    }

    // --- Element access (column-major) ---
    template<typename T>
    constexpr T& Matrix<T>::operator()(std::size_t row, std::size_t col) noexcept
    {
        assert(row < m_rows && col < m_cols);
        return storage[col * m_rows + row];
    }

    template<typename T>
    constexpr const T& Matrix<T>::operator()(std::size_t row, std::size_t col) const noexcept
    {
        assert(row < m_rows && col < m_cols);
        return storage[col * m_rows + row];
    }

    // --- RowProxy ---
    template<typename T>
    constexpr T& Matrix<T>::RowProxy::operator[](std::size_t col) noexcept
    {
        assert(storage != nullptr);
        return storage[col * rows + row];
    }

    template<typename T>
    constexpr const T& Matrix<T>::RowProxy::operator[](std::size_t col) const noexcept
    {
        assert(storage != nullptr);
        return storage[col * rows + row];
    }

    template<typename T>
    constexpr typename Matrix<T>::RowProxy Matrix<T>::operator[](std::size_t row) noexcept
    {
        assert(row < m_rows);
        return RowProxy{storage.ptr(), row, m_rows};
    }

    template<typename T>
    constexpr const typename Matrix<T>::RowProxy Matrix<T>::operator[](std::size_t row) const noexcept
    {
        assert(row < m_rows);
        return RowProxy{const_cast<T*>(storage.ptr()), row, m_rows};
    }

    // ===== Functions =====
    template<typename T>
    constexpr void Matrix<T>::setZero() noexcept
    {
        std::fill_n(storage.ptr(), m_rows * m_cols, T{});
    }

    template<typename T>
    constexpr void Matrix<T>::setValue(const T& value) noexcept
    {
        std::fill_n(storage.ptr(), m_rows * m_cols, value);
    }

} // namespace bfp

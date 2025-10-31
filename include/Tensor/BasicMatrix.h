#pragma once
#include <vector>
#include <memory>

namespace Tensor
{

    // Matrix has two options: holding an array (owning) or a pointer to an array (not owning)

    // Carefull: Matrix is in collum major and not usual row major like c++ usually is.

    template<int Rows, int Cols, typename T = float>
    class Matrix
    {
        bfp::Memory<T> storage;

    public:
        // ===== Constructors =====
        constexpr Matrix();                                                             // alloc new memory
        constexpr Matrix(T* external, bfp::MemoryType memType = bfp::MemoryType::HOST); // alias
        constexpr Matrix(std::initializer_list<T> init);                                // alloc + copy
        constexpr Matrix(std::initializer_list<std::initializer_list<T>> init);         // alloc + copy col-major
        template<std::size_t N>
        constexpr Matrix(const T (&arr)[N]);                  // alloc + copy
        explicit constexpr Matrix(const bfp::Memory<T>& mem); // alias (non-owning)
        explicit constexpr Matrix(bfp::Memory<T>&& mem);      // move (owning)

        // Copy other vector (shallow, alias)
        constexpr Matrix(const Matrix& other);
        constexpr Matrix& operator=(const Matrix& other);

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

        constexpr T& operator()(std::size_t row, std::size_t col) noexcept;
        constexpr const T& operator()(std::size_t row, std::size_t col) const noexcept;

        // ===== [][] row-style access =====
        struct RowProxy
        {
            T* storage;
            std::size_t row;
            constexpr T& operator[](std::size_t col) noexcept;
            constexpr const T& operator[](std::size_t col) const noexcept;
        };
        constexpr RowProxy operator[](std::size_t row) noexcept;
        constexpr const RowProxy operator[](std::size_t row) const noexcept;

        // ===== Functions =====
        constexpr void setZero() noexcept;
        constexpr void setValue(const T& value) noexcept;

        // ===== Memory access =====
        bfp::Memory<T>& getMemory() noexcept;
        const bfp::Memory<T>& getMemory() const noexcept;
    };

    // --- Constructors ---
    template<int Rows, int Cols, typename T>
    constexpr Matrix<Rows, Cols, T>::Matrix()
        : storage(bfp::Memory<T>::alloc(Rows * Cols, bfp::MemoryType::HOST))
    {
    }

    template<int Rows, int Cols, typename T>
    constexpr Matrix<Rows, Cols, T>::Matrix(T* external, bfp::MemoryType memType)
        : storage(bfp::Memory<T>::wrap(external, Rows * Cols, false, memType))
    {
        assert(external != nullptr);
    }

    template<int Rows, int Cols, typename T>
    constexpr Matrix<Rows, Cols, T>::Matrix(std::initializer_list<T> init)
        : Matrix()
    {
        assert(init.size() == static_cast<size_t>(Rows * Cols));
        std::copy(init.begin(), init.end(), storage.ptr());
    }

    template<int Rows, int Cols, typename T>
    constexpr Matrix<Rows, Cols, T>::Matrix(std::initializer_list<std::initializer_list<T>> init)
        : Matrix()
    {
        std::size_t row = 0;
        for (auto& r : init)
        {
            std::size_t col = 0;
            for (auto val : r)
            {
                storage[col * Rows + row] = val; // column-major
                ++col;
            }
            ++row;
        }
    }

    template<int Rows, int Cols, typename T>
    template<std::size_t N>
    constexpr Matrix<Rows, Cols, T>::Matrix(const T (&arr)[N])
        : Matrix()
    {
        static_assert(N == static_cast<size_t>(Rows * Cols), "Array length must match Matrix size");
        std::copy_n(arr, Rows * Cols, storage.ptr());
    }

    // Alias (non-owning)
    template<int Rows, int Cols, typename T>
    constexpr Matrix<Rows, Cols, T>::Matrix(const bfp::Memory<T>& mem)
        : storage(mem.makeAlias(0, Rows * Cols))
    {
        assert(mem.capacity() == static_cast<size_t>(Rows * Cols));
    }

      // Copy constructor
    template<int Rows, int Cols, typename T>
    constexpr Matrix<Rows, Cols, T>::Matrix(const Matrix& other)
        : storage(other.storage.makeAlias(0, static_cast<size_t>(Rows*Cols))) // alias memory
    {
    }

    template<int Rows, int Cols, typename T>
    constexpr  Matrix<Rows, Cols, T>& Matrix<Rows, Cols, T>::operator=(const Matrix& other)
    {
        if (this != &other)
        {
            storage.free();                                                    // free owned memory if any
            storage = other.storage.makeAlias(0, static_cast<size_t>(Rows*Cols)); // alias memory
        }
        return *this;
    }

    // Move (owning)
    template<int Rows, int Cols, typename T>
    constexpr Matrix<Rows, Cols, T>::Matrix(bfp::Memory<T>&& mem)
        : storage(std::move(mem))
    {
        assert(storage.capacity() == static_cast<size_t>(Rows * Cols));
    }

    // Move constructor
    template<int Rows, int Cols, typename T>
    constexpr Matrix<Rows, Cols, T>::Matrix(Matrix&& other) noexcept
        : storage(std::move(other.storage))
    {
        other.storage = bfp::Memory<T>::null(other.storage.memType());
    }

    // Move assignment
    template<int Rows, int Cols, typename T>
    constexpr Matrix<Rows, Cols, T>& Matrix<Rows, Cols, T>::operator=(Matrix&& other) noexcept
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
    template<int Rows, int Cols, typename T>
    Matrix<Rows, Cols, T>::~Matrix() { storage.free(); }

    // --- Accessors ---
    template<int Rows, int Cols, typename T>
    constexpr T* Matrix<Rows, Cols, T>::data() noexcept { return storage.ptr(); }

    template<int Rows, int Cols, typename T>
    constexpr const T* Matrix<Rows, Cols, T>::data() const noexcept { return storage.ptr(); }

    template<int Rows, int Cols, typename T>
    constexpr std::size_t Matrix<Rows, Cols, T>::size() const noexcept { return Rows * Cols; }

    template<int Rows, int Cols, typename T>
    constexpr std::size_t Matrix<Rows, Cols, T>::rows() const noexcept { return Rows; }

    template<int Rows, int Cols, typename T>
    constexpr std::size_t Matrix<Rows, Cols, T>::cols() const noexcept { return Cols; }

    // --- Element access ---
    template<int Rows, int Cols, typename T>
    constexpr T& Matrix<Rows, Cols, T>::operator()(std::size_t row, std::size_t col) noexcept
    {
        return storage[col * Rows + row];
    }

    template<int Rows, int Cols, typename T>
    constexpr const T& Matrix<Rows, Cols, T>::operator()(std::size_t row, std::size_t col) const noexcept
    {
        return storage[col * Rows + row];
    }

    // --- RowProxy ---
    template<int Rows, int Cols, typename T>
    constexpr T& Matrix<Rows, Cols, T>::RowProxy::operator[](std::size_t col) noexcept
    {
        return storage[col * Rows + row];
    }

    template<int Rows, int Cols, typename T>
    constexpr const T& Matrix<Rows, Cols, T>::RowProxy::operator[](std::size_t col) const noexcept
    {
        return storage[col * Rows + row];
    }

    template<int Rows, int Cols, typename T>
    constexpr typename Matrix<Rows, Cols, T>::RowProxy Matrix<Rows, Cols, T>::operator[](std::size_t row) noexcept
    {
        return RowProxy{storage.ptr(), row};
    }

    template<int Rows, int Cols, typename T>
    constexpr const typename Matrix<Rows, Cols, T>::RowProxy Matrix<Rows, Cols, T>::operator[](std::size_t row) const noexcept
    {
        return RowProxy{storage.ptr(), row};
    }

    // --- Functions ---
    template<int Rows, int Cols, typename T>
    constexpr void Matrix<Rows, Cols, T>::setZero() noexcept
    {
        std::fill_n(storage.ptr(), Rows * Cols, T{});
    }

    template<int Rows, int Cols, typename T>
    constexpr void Matrix<Rows, Cols, T>::setValue(const T& value) noexcept
    {
        std::fill_n(storage.ptr(), Rows * Cols, value);
    }

    // --- Memory access ---
    template<int Rows, int Cols, typename T>
    bfp::Memory<T>& Matrix<Rows, Cols, T>::getMemory() noexcept { return storage; }

    template<int Rows, int Cols, typename T>
    const bfp::Memory<T>& Matrix<Rows, Cols, T>::getMemory() const noexcept { return storage; }

}

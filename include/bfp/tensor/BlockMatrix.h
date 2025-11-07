#pragma once

#include "bfp/Memory.h"
#include "bfp/tensor/BasicMatrix.h"
namespace bfp
{
    // Important: This is currently a Matrix out of vectors. Perhaps we want to change it to a Matrix out of quadratic blocks.

    /* Current Structure:

       1 3 5 7
       1 3 5 7
       2 4 6 8
       2 4 6 8

       Alternative structure
       1 1 3 3
       1 1 3 3
       2 2 4 4
       2 2 4 4
     */

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    class BlockMatrix
    {
        static_assert(BlockSize > 0, "BlockSize must be > 0");

        std::size_t m_rows;
        std::size_t m_cols;
        bfp::Memory<Element_T> storageElement;
        bfp::Memory<Scale_T> storageScale;
        bfp::Memory<Bias_T> storageBias;

    public:
        // ===== Constructors =====
        constexpr BlockMatrix();
        constexpr BlockMatrix(std::size_t rows, std::size_t cols); // allocate new memory
        constexpr BlockMatrix(std::size_t rows, std::size_t cols,
                              Element_T* elements,
                              Scale_T* scales,
                              Bias_T* biases,
                              bfp::MemoryType memType = bfp::MemoryType::HOST); // alias
        constexpr BlockMatrix(std::size_t rows, std::size_t cols,
                              std::initializer_list<Element_T> initElements,
                              std::initializer_list<Scale_T> initScales,
                              std::initializer_list<Bias_T> initBiases,
                              bfp::MemoryType memType = bfp::MemoryType::HOST); // alloc + copy

        // Copy (shallow alias)
        constexpr BlockMatrix(const BlockMatrix& other);
        constexpr BlockMatrix& operator=(const BlockMatrix& other);

        // Move semantics, transfer ownership
        constexpr BlockMatrix(BlockMatrix&& other) noexcept;
        constexpr BlockMatrix& operator=(BlockMatrix&& other) noexcept;

        ~BlockMatrix();

        // ===== Accessors =====
        constexpr Element_T* elements() noexcept;
        constexpr const Element_T* elements() const noexcept;

        constexpr Scale_T* scales() noexcept;
        constexpr const Scale_T* scales() const noexcept;

        constexpr Bias_T* biases() noexcept;
        constexpr const Bias_T* biases() const noexcept;

        constexpr std::size_t rows() const noexcept;
        constexpr std::size_t cols() const noexcept;
        constexpr std::size_t size() const noexcept;       // total elements
        constexpr std::size_t blockCount() const noexcept; // (Rows*Cols) / BlockSize

        // ===== Value access =====
        constexpr const float operator()(std::size_t row, std::size_t col) const noexcept;
    };

    // ===== Constructors =====
    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T>::BlockMatrix()
        : m_rows(0), m_cols(0)
    {
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T>::BlockMatrix(std::size_t rows, std::size_t cols)
        : m_rows(rows), m_cols(cols), storageElement(bfp::Memory<Element_T>::alloc(rows * cols, bfp::MemoryType::HOST)), storageScale(bfp::Memory<Scale_T>::alloc((rows * cols) / BlockSize, bfp::MemoryType::HOST)), storageBias(bfp::Memory<Bias_T>::alloc((rows * cols) / BlockSize, bfp::MemoryType::HOST))
    {
        assert((rows * cols) % BlockSize == 0 && "Total elements must be divisible by BlockSize");
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T>::BlockMatrix(
        std::size_t rows,
        std::size_t cols,
        Element_T* elements,
        Scale_T* scales,
        Bias_T* biases,
        bfp::MemoryType memType)
        : m_rows(rows),
          m_cols(cols),
          storageElement(bfp::Memory<Element_T>::wrap(elements, rows * cols, false, memType)),
          storageScale(bfp::Memory<Scale_T>::wrap(scales, (rows * cols) / BlockSize, false, memType)),
          storageBias(bfp::Memory<Bias_T>::wrap(biases, (rows * cols) / BlockSize, false, memType))
    {
        assert(elements != nullptr && scales != nullptr && biases != nullptr);
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T>::BlockMatrix(
        std::size_t rows,
        std::size_t cols,
        std::initializer_list<Element_T> initElements,
        std::initializer_list<Scale_T> initScales,
        std::initializer_list<Bias_T> initBiases,
        bfp::MemoryType memType)
        : BlockMatrix(rows, cols) // delegate to rows/cols constructor to allocate memory
    {
        assert(initElements.size() == rows * cols);
        assert(initScales.size() == (rows * cols) / BlockSize);
        assert(initBiases.size() == (rows * cols) / BlockSize);

        std::copy(initElements.begin(), initElements.end(), storageElement.ptr());
        std::copy(initScales.begin(), initScales.end(), storageScale.ptr());
        std::copy(initBiases.begin(), initBiases.end(), storageBias.ptr());
    }

    // ===== Copy semantics (shallow alias) =====
    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T>::BlockMatrix(const BlockMatrix& other)
        : m_rows(other.m_rows),
          m_cols(other.m_cols),
          storageElement(other.storageElement.makeAlias(0, other.m_rows * other.m_cols)),
          storageScale(other.storageScale.makeAlias(0, (other.m_rows * other.m_cols) / BlockSize)),
          storageBias(other.storageBias.makeAlias(0, (other.m_rows * other.m_cols) / BlockSize))
    {
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T>&
    BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T>::operator=(const BlockMatrix& other)
    {
        if (this != &other)
        {
            m_rows = other.m_rows;
            m_cols = other.m_cols;

            storageElement.free(); // free previous memory if any
            storageScale.free();
            storageBias.free();

            storageElement = other.storageElement.makeAlias(0, other.m_rows * other.m_cols);
            storageScale = other.storageScale.makeAlias(0, (other.m_rows * other.m_cols) / BlockSize);
            storageBias = other.storageBias.makeAlias(0, (other.m_rows * other.m_cols) / BlockSize);
        }
        return *this;
    }

    // ===== Move semantics =====
    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T>::BlockMatrix(BlockMatrix&& other) noexcept
        : m_rows(other.m_rows), m_cols(other.m_cols), storageElement(std::move(other.storageElement)), storageScale(std::move(other.storageScale)), storageBias(std::move(other.storageBias))
    {
        other.m_rows = 0;
        other.m_cols = 0;
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T>&
    BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T>::operator=(BlockMatrix&& other) noexcept
    {
        if (this != &other)
        {
            m_rows = other.m_rows;
            m_cols = other.m_cols;
            storageElement.free();
            storageScale.free();
            storageBias.free();
            storageElement = std::move(other.storageElement);
            storageScale = std::move(other.storageScale);
            storageBias = std::move(other.storageBias);

            other.m_rows = 0;
            other.m_cols = 0;
        }
        return *this;
    }

    // ===== Destructor =====
    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T>::~BlockMatrix()
    {
        storageElement.free();
        storageScale.free();
        storageBias.free();
    }

    // ===== Accessors =====
    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr Element_T* BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T>::elements() noexcept
    {
        return storageElement.ptr();
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr const Element_T* BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T>::elements() const noexcept
    {
        return storageElement.ptr();
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr Scale_T* BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T>::scales() noexcept
    {
        return storageScale.ptr();
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr const Scale_T* BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T>::scales() const noexcept
    {
        return storageScale.ptr();
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr Bias_T* BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T>::biases() noexcept
    {
        return storageBias.ptr();
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr const Bias_T* BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T>::biases() const noexcept
    {
        return storageBias.ptr();
    }

    // ===== Size / dims =====
    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr std::size_t BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T>::rows() const noexcept
    {
        return m_rows;
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr std::size_t BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T>::cols() const noexcept
    {
        return m_cols;
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr std::size_t BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T>::size() const noexcept
    {
        return m_rows * m_cols;
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr std::size_t BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T>::blockCount() const noexcept
    {
        return (m_rows * m_cols) / BlockSize;
    }

    // ===== Value access =====
    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr const float BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T>::operator()(std::size_t row, std::size_t col) const noexcept
    {
        assert(row < m_rows && col < m_cols);

        const size_t idx = col * m_rows + row; // column-major
        const size_t b = idx / BlockSize;
        return static_cast<float>(storageElement[idx]) * static_cast<float>(storageScale[b]) + static_cast<float>(storageBias[b]);
    }

}

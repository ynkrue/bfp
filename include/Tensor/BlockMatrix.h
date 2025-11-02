#pragma once

#include <vector>
#include <memory>

#include "Tensor/BasicMatrix.h"

namespace Tensor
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

    template<int Rows, int Cols, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    class BlockMatrix
    {
        static_assert(BlockSize > 0, "BlockSize must be > 0");
        static_assert((Rows * Cols) % BlockSize == 0, "Total elements (Rows*Cols) must be divisible by BlockSize");

        bfp::Memory<Element_T> storageElement;
        bfp::Memory<Scale_T> storageScale;
        bfp::Memory<Bias_T> storageBias;

    public:
        // ===== Constructors =====
        constexpr BlockMatrix(); // allocate new memory for elements, scales, biases
        constexpr BlockMatrix(Element_T* elements,
                              Scale_T* scales,
                              Bias_T* biases,
                              bfp::MemoryType memType = bfp::MemoryType::HOST); // alias
        constexpr BlockMatrix(std::initializer_list<Element_T> initElements,
                              std::initializer_list<Scale_T> initScales = {},
                              std::initializer_list<Bias_T> initBiases = {}); // alloc + copy

        // Copy (shallow alias)
        constexpr BlockMatrix(const BlockMatrix& other);
        constexpr BlockMatrix& operator=(const BlockMatrix& other);

        // Move semantics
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
    template<int Rows, int Cols, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockMatrix<Rows, Cols, BlockSize, Element_T, Scale_T, Bias_T>::BlockMatrix()
        : storageElement(bfp::Memory<Element_T>::alloc(static_cast<size_t>(Rows * Cols), bfp::MemoryType::HOST)),
          storageScale(bfp::Memory<Scale_T>::alloc(static_cast<size_t>((Rows * Cols) / BlockSize),
                                                   bfp::MemoryType::HOST)),
          storageBias(bfp::Memory<Bias_T>::alloc(static_cast<size_t>((Rows * Cols) / BlockSize),
                                                 bfp::MemoryType::HOST))
    {
    }

    template<int Rows, int Cols, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockMatrix<Rows, Cols, BlockSize, Element_T, Scale_T, Bias_T>::BlockMatrix(
        Element_T* elements, Scale_T* scales, Bias_T* biases, bfp::MemoryType memType)
        : storageElement(bfp::Memory<Element_T>::wrap(elements, static_cast<size_t>(Rows * Cols), false, memType)),
          storageScale(bfp::Memory<Scale_T>::wrap(scales, static_cast<size_t>((Rows * Cols) / BlockSize), false, memType)),
          storageBias(bfp::Memory<Bias_T>::wrap(biases, static_cast<size_t>((Rows * Cols) / BlockSize), false, memType))
    {
        assert(elements != nullptr && scales != nullptr && biases != nullptr);
    }

    template<int Rows, int Cols, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockMatrix<Rows, Cols, BlockSize, Element_T, Scale_T, Bias_T>::BlockMatrix(
        std::initializer_list<Element_T> initElements,
        std::initializer_list<Scale_T> initScales,
        std::initializer_list<Bias_T> initBiases)
        : BlockMatrix()
    {
        const size_t size = static_cast<size_t>(Rows * Cols);
        const size_t numberblocks = static_cast<size_t>(size / BlockSize);
        assert(initElements.size() == size);
        assert(initBiases.size() == numberblocks);
        assert(initScales.size() == numberblocks);

        std::copy(initElements.begin(), initElements.end(), storageElement.ptr());
        std::copy(initScales.begin(), initScales.end(), storageScale.ptr());
        std::copy(initBiases.begin(), initBiases.end(), storageBias.ptr());
    }

    // ===== Copy / Move semantics =====
    template<int Rows, int Cols, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockMatrix<Rows, Cols, BlockSize, Element_T, Scale_T, Bias_T>::BlockMatrix(const BlockMatrix& other)
        : storageElement(other.storageElement.makeAlias(0, static_cast<size_t>(Rows * Cols))),
          storageScale(other.storageScale.makeAlias(0, static_cast<size_t>((Rows * Cols) / BlockSize))),
          storageBias(other.storageBias.makeAlias(0, static_cast<size_t>((Rows * Cols) / BlockSize)))
    {
    }

    template<int Rows, int Cols, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockMatrix<Rows, Cols, BlockSize, Element_T, Scale_T, Bias_T>&
    BlockMatrix<Rows, Cols, BlockSize, Element_T, Scale_T, Bias_T>::operator=(const BlockMatrix& other)
    {
        if (this != &other)
        {
            storageElement.free();
            storageScale.free();
            storageBias.free();

            storageElement = other.storageElement.makeAlias(0, static_cast<size_t>(Rows * Cols));
            storageScale = other.storageScale.makeAlias(0, static_cast<size_t>((Rows * Cols) / BlockSize));
            storageBias = other.storageBias.makeAlias(0, static_cast<size_t>((Rows * Cols) / BlockSize));
        }
        return *this;
    }

    // ===== Move semantics =====
    template<int Rows, int Cols, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockMatrix<Rows, Cols, BlockSize, Element_T, Scale_T, Bias_T>::BlockMatrix(BlockMatrix&& other) noexcept
        : storageElement(std::move(other.storageElement)),
          storageScale(std::move(other.storageScale)),
          storageBias(std::move(other.storageBias))
    {
        other.storageElement = bfp::Memory<Element_T>::null(other.storageElement.memType());
        other.storageScale = bfp::Memory<Scale_T>::null(other.storageScale.memType());
        other.storageBias = bfp::Memory<Bias_T>::null(other.storageBias.memType());
    }

    template<int Rows, int Cols, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockMatrix<Rows, Cols, BlockSize, Element_T, Scale_T, Bias_T>&
    BlockMatrix<Rows, Cols, BlockSize, Element_T, Scale_T, Bias_T>::operator=(BlockMatrix&& other) noexcept
    {
        if (this != &other)
        {
            storageElement.free();
            storageScale.free();
            storageBias.free();

            storageElement = std::move(other.storageElement);
            storageScale = std::move(other.storageScale);
            storageBias = std::move(other.storageBias);

            other.storageElement = bfp::Memory<Element_T>::null(other.storageElement.memType());
            other.storageScale = bfp::Memory<Scale_T>::null(other.storageScale.memType());
            other.storageBias = bfp::Memory<Bias_T>::null(other.storageBias.memType());
        }
        return *this;
    }

    // ===== Destructor =====
    template<int Rows, int Cols, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    BlockMatrix<Rows, Cols, BlockSize, Element_T, Scale_T, Bias_T>::~BlockMatrix()
    {
        storageElement.free();
        storageScale.free();
        storageBias.free();
    }

    // ===== Accessors =====
    template<int Rows, int Cols, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr Element_T* BlockMatrix<Rows, Cols, BlockSize, Element_T, Scale_T, Bias_T>::elements() noexcept
    {
        return storageElement.ptr();
    }

    template<int Rows, int Cols, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr const Element_T* BlockMatrix<Rows, Cols, BlockSize, Element_T, Scale_T, Bias_T>::elements() const noexcept
    {
        return storageElement.ptr();
    }

    template<int Rows, int Cols, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr Scale_T* BlockMatrix<Rows, Cols, BlockSize, Element_T, Scale_T, Bias_T>::scales() noexcept
    {
        return storageScale.ptr();
    }

    template<int Rows, int Cols, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr const Scale_T* BlockMatrix<Rows, Cols, BlockSize, Element_T, Scale_T, Bias_T>::scales() const noexcept
    {
        return storageScale.ptr();
    }

    template<int Rows, int Cols, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr Bias_T* BlockMatrix<Rows, Cols, BlockSize, Element_T, Scale_T, Bias_T>::biases() noexcept
    {
        return storageBias.ptr();
    }

    template<int Rows, int Cols, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr const Bias_T* BlockMatrix<Rows, Cols, BlockSize, Element_T, Scale_T, Bias_T>::biases() const noexcept
    {
        return storageBias.ptr();
    }

    // ===== Size / dims =====
    template<int Rows, int Cols, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr std::size_t BlockMatrix<Rows, Cols, BlockSize, Element_T, Scale_T, Bias_T>::rows() const noexcept
    {
        return static_cast<std::size_t>(Rows);
    }

    template<int Rows, int Cols, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr std::size_t BlockMatrix<Rows, Cols, BlockSize, Element_T, Scale_T, Bias_T>::cols() const noexcept
    {
        return static_cast<std::size_t>(Cols);
    }

    template<int Rows, int Cols, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr std::size_t BlockMatrix<Rows, Cols, BlockSize, Element_T, Scale_T, Bias_T>::size() const noexcept
    {
        return static_cast<std::size_t>(Rows * Cols);
    }

    template<int Rows, int Cols, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr std::size_t BlockMatrix<Rows, Cols, BlockSize, Element_T, Scale_T, Bias_T>::blockCount() const noexcept
    {
        return static_cast<std::size_t>((Rows * Cols) / BlockSize);
    }

    template<int Rows, int Cols, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr const float BlockMatrix<Rows, Cols, BlockSize, Element_T, Scale_T, Bias_T>::operator()(std::size_t row, std::size_t col) const noexcept
    {

        assert(row < Rows && col < Cols);

        // Column-major layout
        const size_t idx = col * Rows + row;
        const size_t b = idx / BlockSize;
        return static_cast<float>(storageElement[idx]) * static_cast<float>(storageScale[b]) +
               static_cast<float>(storageBias[b]);
    }
}

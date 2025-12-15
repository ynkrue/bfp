#pragma once

#include <cassert>

#include "bfp/Memory.h"
#include "bfp/tensor/BasicMatrix.h"

#if BFP_CUDA_ENABLED
#include "bfp/cu/quantization/FP8_QuantizationKernels.h"
#endif

namespace bfp
{
    // Important: Matrix is composed of blocks. The memory of each block is contiguous in memory.
    // Both how Blocks are allignd in memory and how data inside blocks is allinged can be decided
    // using template parameters

    /* Current Structure:
       1 1 3 3
       1 1 3 3
       2 2 4 4
       2 2 4 4
     */

    struct BlockRowMajor
    {
        static constexpr inline std::size_t blockIndex(std::size_t br, std::size_t bc,
                                                       std::size_t numBlockRows,
                                                       std::size_t numBlockCols) noexcept
        {
            return br * numBlockCols + bc;
        }
    };

    struct BlockColMajor
    {
        static constexpr inline std::size_t blockIndex(std::size_t br, std::size_t bc,
                                                       std::size_t numBlockRows,
                                                       std::size_t numBlockCols) noexcept
        {
            return bc * numBlockRows + br;
        }
    };

    struct ElemRowMajor
    {
        static constexpr inline std::size_t elemIndex(std::size_t r, std::size_t c,
                                                      std::size_t B) noexcept
        {
            return r * B + c;
        }
    };

    struct ElemColMajor
    {
        static constexpr inline std::size_t elemIndex(std::size_t r, std::size_t c,
                                                      std::size_t B) noexcept
        {
            return c * B + r;
        }
    };

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T, typename BlockLayout = BlockRowMajor, typename ElemLayout = ElemColMajor>
    class BlockMatrix
    {
        static_assert(BlockSize > 0, "BlockSize must be > 0");

        std::size_t m_rows;
        std::size_t m_cols;
        std::size_t m_blockRows;
        std::size_t m_blockCols;
        bfp::Memory<Element_T> storageElement;
        bfp::Memory<Scale_T> storageScale;
        bfp::Memory<Bias_T> storageBias;

    public:
        // ===== Constructors =====
        constexpr BlockMatrix();
        constexpr BlockMatrix(std::size_t rows, std::size_t cols, bfp::MemoryType memType = bfp::MemoryType::HOST); // allocate new memory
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

        // Quantization
        constexpr BlockMatrix& operator=(const Matrix<float>& src);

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
        constexpr std::size_t blockCount() const noexcept; // (Rows*Cols) / BlockSize^2

        constexpr bfp::MemoryType memType() const noexcept;

        // ===== Value access =====
        constexpr float operator()(std::size_t row, std::size_t col) const noexcept;
    };

    // ===== Constructors =====
    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T, typename BlockLayout, typename ElemLayout>
    constexpr BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T, BlockLayout, ElemLayout>::BlockMatrix()
        : m_rows(0), m_cols(0), m_blockRows(0), m_blockCols(0)
    {
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T, typename BlockLayout, typename ElemLayout>
    constexpr BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T, BlockLayout, ElemLayout>::BlockMatrix(std::size_t rows, std::size_t cols, bfp::MemoryType memType)
        : m_rows(rows), m_cols(cols), m_blockRows(rows / BlockSize), m_blockCols(cols / BlockSize), storageElement(bfp::Memory<Element_T>::alloc(rows * cols, memType)), storageScale(bfp::Memory<Scale_T>::alloc((rows * cols) / BlockSize, memType)), storageBias(bfp::Memory<Bias_T>::alloc((rows * cols) / BlockSize, memType))
    {
        assert((rows * cols) % BlockSize == 0 && "Total elements must be divisible by BlockSize");
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T, typename BlockLayout, typename ElemLayout>
    constexpr BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T, BlockLayout, ElemLayout>::BlockMatrix(
        std::size_t rows,
        std::size_t cols,
        Element_T* elements,
        Scale_T* scales,
        Bias_T* biases,
        bfp::MemoryType memType)
        : m_rows(rows),
          m_cols(cols),
          m_blockRows(rows / BlockSize),
          m_blockCols(cols / BlockSize),
          storageElement(bfp::Memory<Element_T>::wrap(elements, rows * cols, false, memType)),
          storageScale(bfp::Memory<Scale_T>::wrap(scales, m_blockRows * m_blockCols, false, memType)),
          storageBias(bfp::Memory<Bias_T>::wrap(biases, m_blockRows * m_blockCols, false, memType))
    {
        assert(elements != nullptr && scales != nullptr && biases != nullptr);
        assert(rows % BlockSize == 0);
        assert(cols % BlockSize == 0);

        // Check 32-byte alignment
        assert(reinterpret_cast<std::uintptr_t>(elements) % 32 == 0 && "elements not 32-byte aligned");
        assert(reinterpret_cast<std::uintptr_t>(scales) % 32 == 0 && "scales not 32-byte aligned");
        assert(reinterpret_cast<std::uintptr_t>(biases) % 32 == 0 && "biases not 32-byte aligned");
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T, typename BlockLayout, typename ElemLayout>
    constexpr BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T, BlockLayout, ElemLayout>::BlockMatrix(
        std::size_t rows,
        std::size_t cols,
        std::initializer_list<Element_T> initElements,
        std::initializer_list<Scale_T> initScales,
        std::initializer_list<Bias_T> initBiases,
        bfp::MemoryType memType)
        : BlockMatrix(rows, cols) // delegate to rows/cols constructor to allocate memory
    {
        assert(initElements.size() == rows * cols);
        assert(initScales.size() == m_blockRows * m_blockCols);
        assert(initBiases.size() == m_blockRows * m_blockCols);

        std::copy(initElements.begin(), initElements.end(), storageElement.ptr());
        std::copy(initScales.begin(), initScales.end(), storageScale.ptr());
        std::copy(initBiases.begin(), initBiases.end(), storageBias.ptr());
    }

    // ===== Copy semantics (shallow alias) =====
    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T, typename BlockLayout, typename ElemLayout>
    constexpr BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T, BlockLayout, ElemLayout>::BlockMatrix(const BlockMatrix& other)
        : m_rows(other.m_rows),
          m_cols(other.m_cols),
          m_blockRows(other.m_blockRows),
          m_blockCols(other.m_blockCols),
          storageElement(other.storageElement.makeAlias(0, other.m_rows * other.m_cols)),
          storageScale(other.storageScale.makeAlias(0, other.m_blockRows * other.m_blockCols)),
          storageBias(other.storageBias.makeAlias(0, other.m_blockRows * other.m_blockCols))
    {
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T, typename BlockLayout, typename ElemLayout>
    constexpr BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T, BlockLayout, ElemLayout>&
    BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T, BlockLayout, ElemLayout>::operator=(const BlockMatrix& other)
    {
        if (this != &other)
        {
            m_rows = other.m_rows;
            m_cols = other.m_cols;
            m_blockRows = other.m_blockRows,
            m_blockCols = other.m_blockCols,

            storageElement.free(); // free previous memory if any
            storageScale.free();
            storageBias.free();

            storageElement = other.storageElement.makeAlias(0, other.m_rows * other.m_cols);
            storageScale = other.storageScale.makeAlias(0, other.m_blockRows * other.m_blockCols);
            storageBias = other.storageBias.makeAlias(0, other.m_blockRows * other.m_blockCols);
        }
        return *this;
    }

    // ===== Move semantics =====
    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T, typename BlockLayout, typename ElemLayout>
    constexpr BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T, BlockLayout, ElemLayout>::BlockMatrix(BlockMatrix&& other) noexcept
        : m_rows(other.m_rows), m_cols(other.m_cols), m_blockRows(other.m_blockRows), m_blockCols(other.m_blockCols), storageElement(std::move(other.storageElement)), storageScale(std::move(other.storageScale)), storageBias(std::move(other.storageBias))
    {
        other.m_rows = 0;
        other.m_cols = 0;
        other.m_blockRows = 0;
        other.m_blockCols = 0;
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T, typename BlockLayout, typename ElemLayout>
    constexpr BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T, BlockLayout, ElemLayout>&
    BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T, BlockLayout, ElemLayout>::operator=(BlockMatrix&& other) noexcept
    {
        if (this != &other)
        {
            m_rows = other.m_rows;
            m_cols = other.m_cols;
            m_blockRows = other.m_blockRows,
            m_blockCols = other.m_blockCols,
            storageElement.free();
            storageScale.free();
            storageBias.free();
            storageElement = std::move(other.storageElement);
            storageScale = std::move(other.storageScale);
            storageBias = std::move(other.storageBias);

            other.m_rows = 0;
            other.m_cols = 0;
            other.m_blockRows = 0;
            other.m_blockCols = 0;
        }
        return *this;
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T, typename BlockLayout, typename ElemLayout>
    constexpr BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T, BlockLayout, ElemLayout>&
    BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T, BlockLayout, ElemLayout>::operator=(
        const Matrix<float>& src)
    {
#if BFP_CUDA_ENABLED
        if (memType() == bfp::MemoryType::DEVICE)
        {
            bfp::cu::quantization::launchEncode2D<BlockSize>(m_rows, m_cols, src.data(), scales(), biases(), elements());
        }
#endif // BFP_CUDA_ENABLED
	return *this;
    }

    // ===== Destructor =====
    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T, typename BlockLayout, typename ElemLayout>
    BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T, BlockLayout, ElemLayout>::~BlockMatrix()
    {
        storageElement.free();
        storageScale.free();
        storageBias.free();
    }

    // ===== Accessors =====
    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T, typename BlockLayout, typename ElemLayout>
    constexpr Element_T* BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T, BlockLayout, ElemLayout>::elements() noexcept
    {
        return storageElement.ptr();
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T, typename BlockLayout, typename ElemLayout>
    constexpr const Element_T* BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T, BlockLayout, ElemLayout>::elements() const noexcept
    {
        return storageElement.ptr();
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T, typename BlockLayout, typename ElemLayout>
    constexpr Scale_T* BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T, BlockLayout, ElemLayout>::scales() noexcept
    {
        return storageScale.ptr();
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T, typename BlockLayout, typename ElemLayout>
    constexpr const Scale_T* BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T, BlockLayout, ElemLayout>::scales() const noexcept
    {
        return storageScale.ptr();
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T, typename BlockLayout, typename ElemLayout>
    constexpr Bias_T* BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T, BlockLayout, ElemLayout>::biases() noexcept
    {
        return storageBias.ptr();
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T, typename BlockLayout, typename ElemLayout>
    constexpr const Bias_T* BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T, BlockLayout, ElemLayout>::biases() const noexcept
    {
        return storageBias.ptr();
    }

    // ===== Size / dims =====
    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T, typename BlockLayout, typename ElemLayout>
    constexpr std::size_t BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T, BlockLayout, ElemLayout>::rows() const noexcept
    {
        return m_rows;
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T, typename BlockLayout, typename ElemLayout>
    constexpr std::size_t BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T, BlockLayout, ElemLayout>::cols() const noexcept
    {
        return m_cols;
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T, typename BlockLayout, typename ElemLayout>
    constexpr std::size_t BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T, BlockLayout, ElemLayout>::size() const noexcept
    {
        return m_rows * m_cols;
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T, typename BlockLayout, typename ElemLayout>
    constexpr std::size_t BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T, BlockLayout, ElemLayout>::blockCount() const noexcept
    {
        return m_blockRows * m_blockCols;
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T, typename BlockLayout, typename ElemLayout>
    constexpr bfp::MemoryType BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T, BlockLayout, ElemLayout>::memType() const noexcept
    {
        return storageElement.memType();
    }

    // ===== Value access =====
    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T, typename BlockLayout, typename ElemLayout>
    constexpr float BlockMatrix<BlockSize, Element_T, Scale_T, Bias_T, BlockLayout, ElemLayout>::operator()(std::size_t row, std::size_t col) const noexcept

    {
        assert(row < m_rows && col < m_cols);

        const std::size_t br = row / BlockSize;
        const std::size_t bc = col / BlockSize;

        const std::size_t lr = row % BlockSize;
        const std::size_t lc = col % BlockSize;

        const std::size_t blockIdx =
            BlockLayout::blockIndex(br, bc, m_blockRows, m_blockCols);

        const std::size_t elemInsideBlock =
            ElemLayout::elemIndex(lr, lc, BlockSize);

        const std::size_t elemIdx =
            blockIdx * (BlockSize * BlockSize) + elemInsideBlock;

        return static_cast<float>(storageElement[elemIdx]) * static_cast<float>(storageScale[blockIdx]) + static_cast<float>(storageBias[blockIdx]);
    }
}

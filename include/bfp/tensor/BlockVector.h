#pragma once

#include <cassert>
#include <cblas.h>
#include <omp.h>
#include <algorithm>
#include <initializer_list>

#include "bfp/Memory.h"
#include "bfp/tensor/BasicVector.h"

namespace bfp
{
    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    class BlockVector
    {
        std::size_t length; // runtime length
        bfp::Memory<Element_T> storageElement;
        bfp::Memory<Scale_T> storageScale;
        bfp::Memory<Bias_T> storageBias;

    public:
        // ===== Constructors =====
        constexpr BlockVector() noexcept;
        constexpr BlockVector(std::size_t length,
                              bfp::MemoryType memType = bfp::MemoryType::HOST); // allocate new
        constexpr BlockVector(Element_T* elements,
                              Scale_T* scales,
                              Bias_T* biases,
                              std::size_t length,
                              bfp::MemoryType memType = bfp::MemoryType::HOST); // alias
        constexpr BlockVector(std::initializer_list<Element_T> initElements,
                              std::initializer_list<Scale_T> initScales = {},
                              std::initializer_list<Bias_T> initBiases = {}); // alloc + copy

        // Copy / Move
        constexpr BlockVector(const BlockVector& other);
        constexpr BlockVector& operator=(const BlockVector& other);

        constexpr BlockVector(BlockVector&& other) noexcept;
        constexpr BlockVector& operator=(BlockVector&& other) noexcept;

        // Copy from Vector (Quantizise)
        template<typename T>
        constexpr BlockVector(const Vector<T>& vec, int blockSize = BlockSize);
        template<typename T>
        constexpr BlockVector& operator=(const Vector<T>& vec);

        ~BlockVector();

        // ===== Accessors =====
        constexpr Element_T* elements() noexcept;
        constexpr const Element_T* elements() const noexcept;

        constexpr Scale_T* scales() noexcept;
        constexpr const Scale_T* scales() const noexcept;

        constexpr Bias_T* biases() noexcept;
        constexpr const Bias_T* biases() const noexcept;

        constexpr void setSize(std::size_t newLength) noexcept;

        constexpr std::size_t size() const noexcept;
        constexpr std::size_t blockCount() const noexcept;

        // ===== Dot product =====
        constexpr float dot(const BlockVector<BlockSize, Element_T, Scale_T, Bias_T>& other) const noexcept;

        inline float dot_manual(const BlockVector<BlockSize, Element_T, Scale_T, Bias_T>& other) const noexcept;

        // ===== Value access =====
        constexpr float operator()(std::size_t i) const noexcept
        {
            assert(i < length);
            return static_cast<float>(storageElement[i]) *
                       static_cast<float>(storageScale[i / BlockSize]) +
                   static_cast<float>(storageBias[i / BlockSize]);
        }
    };

    // ===== Constructors =====
    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockVector<BlockSize, Element_T, Scale_T, Bias_T>::BlockVector() noexcept
        : length(0)
    {
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockVector<BlockSize, Element_T, Scale_T, Bias_T>::BlockVector(std::size_t len, bfp::MemoryType memType)
        : length(len),
          storageElement(bfp::Memory<Element_T>::alloc(len, memType)),
          storageScale(bfp::Memory<Scale_T>::alloc((len + BlockSize - 1) / BlockSize, memType)),
          storageBias(bfp::Memory<Bias_T>::alloc((len + BlockSize - 1) / BlockSize, memType))
    {
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockVector<BlockSize, Element_T, Scale_T, Bias_T>::BlockVector(
        Element_T* elements, Scale_T* scales, Bias_T* biases, std::size_t len, bfp::MemoryType memType)
        : length(len),
          storageElement(bfp::Memory<Element_T>::wrap(elements, len, false, memType)),
          storageScale(bfp::Memory<Scale_T>::wrap(scales, (len + BlockSize - 1) / BlockSize, false, memType)),
          storageBias(bfp::Memory<Bias_T>::wrap(biases, (len + BlockSize - 1) / BlockSize, false, memType))
    {
        assert(elements && scales && biases);
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockVector<BlockSize, Element_T, Scale_T, Bias_T>::BlockVector(
        std::initializer_list<Element_T> initElements,
        std::initializer_list<Scale_T> initScales,
        std::initializer_list<Bias_T> initBiases)
        : BlockVector(initElements.size())
    {
        assert(initScales.size() == blockCount());
        assert(initBiases.size() == blockCount());
        std::copy(initElements.begin(), initElements.end(), storageElement.ptr());
        std::copy(initScales.begin(), initScales.end(), storageScale.ptr());
        std::copy(initBiases.begin(), initBiases.end(), storageBias.ptr());
    }

    // ===== Copy / Move semantics =====
    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockVector<BlockSize, Element_T, Scale_T, Bias_T>::BlockVector(const BlockVector& other)
        : length(other.length),
          storageElement(other.storageElement.makeAlias(0, other.length)),
          storageScale(other.storageScale.makeAlias(0, other.blockCount())),
          storageBias(other.storageBias.makeAlias(0, other.blockCount()))
    {
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockVector<BlockSize, Element_T, Scale_T, Bias_T>&
    BlockVector<BlockSize, Element_T, Scale_T, Bias_T>::operator=(const BlockVector& other)
    {
        if (this != &other)
        {
            storageElement.free();
            storageScale.free();
            storageBias.free();

            length = other.length;
            storageElement = other.storageElement.makeAlias(0, other.length);
            storageScale = other.storageScale.makeAlias(0, other.blockCount());
            storageBias = other.storageBias.makeAlias(0, other.blockCount());
        }
        return *this;
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockVector<BlockSize, Element_T, Scale_T, Bias_T>::BlockVector(BlockVector&& other) noexcept
        : length(other.length),
          storageElement(std::move(other.storageElement)),
          storageScale(std::move(other.storageScale)),
          storageBias(std::move(other.storageBias))
    {
        other.length = 0;
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockVector<BlockSize, Element_T, Scale_T, Bias_T>&
    BlockVector<BlockSize, Element_T, Scale_T, Bias_T>::operator=(BlockVector&& other) noexcept
    {
        if (this != &other)
        {
            storageElement.free();
            storageScale.free();
            storageBias.free();

            length = other.length;
            storageElement = std::move(other.storageElement);
            storageScale = std::move(other.storageScale);
            storageBias = std::move(other.storageBias);

            other.length = 0;
        }
        return *this;
    }

    // ===== Destructor =====
    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    BlockVector<BlockSize, Element_T, Scale_T, Bias_T>::~BlockVector()
    {
        storageElement.free();
        storageScale.free();
        storageBias.free();
    }

    // ===== Accessors =====
    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr Element_T* BlockVector<BlockSize, Element_T, Scale_T, Bias_T>::elements() noexcept
    {
        return storageElement.ptr();
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr const Element_T* BlockVector<BlockSize, Element_T, Scale_T, Bias_T>::elements() const noexcept
    {
        return storageElement.ptr();
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr Scale_T* BlockVector<BlockSize, Element_T, Scale_T, Bias_T>::scales() noexcept
    {
        return storageScale.ptr();
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr const Scale_T* BlockVector<BlockSize, Element_T, Scale_T, Bias_T>::scales() const noexcept
    {
        return storageScale.ptr();
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr Bias_T* BlockVector<BlockSize, Element_T, Scale_T, Bias_T>::biases() noexcept
    {
        return storageBias.ptr();
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr const Bias_T* BlockVector<BlockSize, Element_T, Scale_T, Bias_T>::biases() const noexcept
    {
        return storageBias.ptr();
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr void BlockVector<BlockSize, Element_T, Scale_T, Bias_T>::setSize(std::size_t newLength) noexcept
    {
        length = newLength;

        // Free old memory (if owned)
        storageElement.free();
        storageScale.free();
        storageBias.free();

        // Allocate new memory based on new length
        storageElement = bfp::Memory<Element_T>::alloc(length, bfp::MemoryType::HOST);
        const std::size_t blockCount = (length + BlockSize - 1) / BlockSize;
        storageScale = bfp::Memory<Scale_T>::alloc(blockCount, bfp::MemoryType::HOST);
        storageBias = bfp::Memory<Bias_T>::alloc(blockCount, bfp::MemoryType::HOST);
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr std::size_t BlockVector<BlockSize, Element_T, Scale_T, Bias_T>::size() const noexcept
    {
        return length;
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr std::size_t BlockVector<BlockSize, Element_T, Scale_T, Bias_T>::blockCount() const noexcept
    {
        return (length + BlockSize - 1) / BlockSize;
    }

    // ===== Dot products =====
    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr float BlockVector<BlockSize, Element_T, Scale_T, Bias_T>::dot(
        const BlockVector<BlockSize, Element_T, Scale_T, Bias_T>& other) const noexcept
    {
        assert(length == other.size());
        float result = 0.0f;
        for (std::size_t i = 0; i < length; i += BlockSize)
        {
            const std::size_t blockEnd = std::min(i + BlockSize, length);
            alignas(32) float aBlock[BlockSize];
            alignas(32) float bBlock[BlockSize];

            for (std::size_t j = i; j < blockEnd; ++j)
            {
                aBlock[j - i] = (*this)(j);
                bBlock[j - i] = other(j);
            }

            result += cblas_sdot(static_cast<int>(blockEnd - i), aBlock, 1, bBlock, 1);
        }
        return result;
    }

    template<int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    inline float BlockVector<BlockSize, Element_T, Scale_T, Bias_T>::dot_manual(
        const BlockVector<BlockSize, Element_T, Scale_T, Bias_T>& other) const noexcept
    {
        assert(length == other.size());
        float result = 0.0f;

        const auto* thisE = elements();
        const auto* otherE = other.elements();
        const auto* thisS = storageScale.ptr();
        const auto* otherS = other.storageScale.ptr();
        const auto* thisB = storageBias.ptr();
        const auto* otherB = other.storageBias.ptr();

        const std::size_t blocks = blockCount();

#pragma omp parallel for reduction(+ : result)
        for (std::size_t b = 0; b < blocks; ++b)
        {
            const std::size_t start = b * BlockSize;
            const std::size_t end = std::min(start + BlockSize, length);

            float scaleA = static_cast<float>(thisS[b]);
            float scaleB = static_cast<float>(otherS[b]);
            float biasA = static_cast<float>(thisB[b]);
            float biasB = static_cast<float>(otherB[b]);

            float blockResult = 0.0f;
#pragma omp unroll partial(16)
            for (std::size_t j = start; j < end; ++j)
                blockResult += static_cast<float>(thisE[j]) * static_cast<float>(otherE[j]);

            result += blockResult * scaleA * scaleB;
            result += (end - start) * biasA * biasB;
        }
        return result;
    }
}

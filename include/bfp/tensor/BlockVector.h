#pragma once

#include <cblas.h>

#include "bfp/Memory.h"
#include "bfp/tensor/BasicVector.h"
#include "bfp/quantization/Quantizer.h"

namespace bfp
{
    template<int Length, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    class BlockVector
    {
        bfp::Memory<Element_T> storageElement;
        bfp::Memory<Scale_T> storageScale;
        bfp::Memory<Bias_T> storageBias;

    public:
        // ===== Constructors =====
        constexpr BlockVector(); // allocate new memory for elements, scales, and biases
        constexpr BlockVector(Element_T* elements,
                              Scale_T* scales,
                              Bias_T* biases,
                              bfp::MemoryType memType = bfp::MemoryType::HOST); // alias
        constexpr BlockVector(std::initializer_list<Element_T> initElements,
                              std::initializer_list<Scale_T> initScales = {},
                              std::initializer_list<Bias_T> initBiases = {}); // alloc + copy

        // Copy (shallow alias)
        constexpr BlockVector(const BlockVector& other);
        constexpr BlockVector& operator=(const BlockVector& other);

        // Move semantics
        constexpr BlockVector(BlockVector&& other) noexcept;
        constexpr BlockVector& operator=(BlockVector&& other) noexcept;

        // Copy from normal Vector (convert or expand)
        template<typename T>
        constexpr BlockVector(const Vector<Length, T>& vec); // alloc + copy from Vector
        template<typename T>
        constexpr BlockVector& operator=(const Vector<Length, T>& vec); // assign from Vector

        ~BlockVector();

        // ===== Accessors =====
        constexpr Element_T* elements() noexcept;
        constexpr const Element_T* elements() const noexcept;

        constexpr Scale_T* scales() noexcept;
        constexpr const Scale_T* scales() const noexcept;

        constexpr Bias_T* biases() noexcept;
        constexpr const Bias_T* biases() const noexcept;

        constexpr std::size_t size() const noexcept;       // total elements
        constexpr std::size_t blockCount() const noexcept; // Length / BlockSize

        // ===== Dot product =====
        template<typename Element_U, typename Scale_U, typename Bias_U>
        constexpr float dot(const BlockVector<Length, BlockSize, Element_U, Scale_U, Bias_U>& other) const noexcept;

        template<typename Element_U, typename Scale_U, typename Bias_U>
        constexpr float dot_manual(const BlockVector<Length, BlockSize, Element_U, Scale_U, Bias_U>& other) const noexcept;

        // ===== Value access =====
        constexpr float operator()(std::size_t i) const noexcept;
    };

    // ===== Constructors =====
    template<int Length, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockVector<Length, BlockSize, Element_T, Scale_T, Bias_T>::BlockVector()
        : storageElement(bfp::Memory<Element_T>::alloc(static_cast<size_t>(Length), bfp::MemoryType::HOST)),
          storageScale(bfp::Memory<Scale_T>::alloc(static_cast<size_t>(Length / BlockSize), bfp::MemoryType::HOST)),
          storageBias(bfp::Memory<Bias_T>::alloc(static_cast<size_t>(Length / BlockSize), bfp::MemoryType::HOST))
    {
    }

    template<int Length, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockVector<Length, BlockSize, Element_T, Scale_T, Bias_T>::BlockVector(
        Element_T* elements, Scale_T* scales, Bias_T* biases, bfp::MemoryType memType)
        : storageElement(bfp::Memory<Element_T>::wrap(elements, static_cast<size_t>(Length), false, memType)),
          storageScale(bfp::Memory<Scale_T>::wrap(scales, static_cast<size_t>(Length / BlockSize), false, memType)),
          storageBias(bfp::Memory<Bias_T>::wrap(biases, static_cast<size_t>(Length / BlockSize), false, memType))
    {
        assert(elements != nullptr && scales != nullptr && biases != nullptr);
    }

    template<int Length, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockVector<Length, BlockSize, Element_T, Scale_T, Bias_T>::BlockVector(
        std::initializer_list<Element_T> initElements,
        std::initializer_list<Scale_T> initScales,
        std::initializer_list<Bias_T> initBiases)
        : BlockVector()
    {
        assert(initElements.size() == static_cast<size_t>(Length));
        assert(initScales.size() == static_cast<size_t>(Length / BlockSize));
        assert(initBiases.size() == static_cast<size_t>(Length / BlockSize));

        std::copy(initElements.begin(), initElements.end(), storageElement.ptr());
        std::copy(initScales.begin(), initScales.end(), storageScale.ptr());
        std::copy(initBiases.begin(), initBiases.end(), storageBias.ptr());
    }

    // ===== Copy / Move semantics =====
    template<int Length, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockVector<Length, BlockSize, Element_T, Scale_T, Bias_T>::BlockVector(const BlockVector& other)
        : storageElement(other.storageElement.makeAlias(0, static_cast<size_t>(Length))),
          storageScale(other.storageScale.makeAlias(0, static_cast<size_t>(Length / BlockSize))),
          storageBias(other.storageBias.makeAlias(0, static_cast<size_t>(Length / BlockSize)))
    {
    }

    template<int Length, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockVector<Length, BlockSize, Element_T, Scale_T, Bias_T>&
    BlockVector<Length, BlockSize, Element_T, Scale_T, Bias_T>::operator=(const BlockVector& other)
    {
        if (this != &other)
        {
            storageElement.free();
            storageScale.free();
            storageBias.free();

            storageElement = other.storageElement.makeAlias(0, static_cast<size_t>(Length));
            storageScale = other.storageScale.makeAlias(0, static_cast<size_t>(Length / BlockSize));
            storageBias = other.storageBias.makeAlias(0, static_cast<size_t>(Length / BlockSize));
        }
        return *this;
    }

    // ===== Move semantics =====
    template<int Length, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockVector<Length, BlockSize, Element_T, Scale_T, Bias_T>::BlockVector(BlockVector&& other) noexcept
        : storageElement(std::move(other.storageElement)),
          storageScale(std::move(other.storageScale)),
          storageBias(std::move(other.storageBias))
    {
        other.storageElement = bfp::Memory<Element_T>::null(other.storageElement.memType());
        other.storageScale = bfp::Memory<Scale_T>::null(other.storageScale.memType());
        other.storageBias = bfp::Memory<Bias_T>::null(other.storageBias.memType());
    }

    template<int Length, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr BlockVector<Length, BlockSize, Element_T, Scale_T, Bias_T>&
    BlockVector<Length, BlockSize, Element_T, Scale_T, Bias_T>::operator=(BlockVector&& other) noexcept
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

    // ===== Copy from normal Vector (quantize / expand) =====
    template<int Length, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    template<typename T>
    constexpr BlockVector<Length, BlockSize, Element_T, Scale_T, Bias_T>::BlockVector(const Vector<Length, T>& vec)
        : BlockVector()
    {
        assert(vec.data() != nullptr);
        // TODO: Fill in the definitve function call
        quantization::Quantizer<quantization::QuantPolicy::MaxAbs>::quantize_f32_scale_bias<BlockSize>(vec.data(), storageElement.ptr(), storageScale.ptr(), storageBias.ptr(), Length);
    }

    template<int Length, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    template<typename T>
    constexpr BlockVector<Length, BlockSize, Element_T, Scale_T, Bias_T>&
    BlockVector<Length, BlockSize, Element_T, Scale_T, Bias_T>::operator=(const Vector<Length, T>& vec)
    {
        assert(vec.data() != nullptr);

        // Maybe instead of freeing and then allocate, check if currently not owning and allocate in that case. This way no free is needed.
        storageElement.free();
        storageScale.free();
        storageBias.free();

        storageElement = bfp::Memory<Element_T>::alloc(static_cast<size_t>(Length), bfp::MemoryType::HOST);
        storageScale = bfp::Memory<Scale_T>::alloc(static_cast<size_t>(Length / BlockSize), bfp::MemoryType::HOST);
        storageBias = bfp::Memory<Bias_T>::alloc(static_cast<size_t>(Length / BlockSize), bfp::MemoryType::HOST);

        // TODO: Fill in the definitve function call
        quantization::Quantizer<quantization::QuantPolicy::MaxAbs>::quantize_f32_scale_bias<Length, BlockSize>(vec.data(), storageElement.ptr(), storageScale.ptr(), storageBias.ptr(), Length);
        return *this;
    }

    // ===== Destructor =====
    template<int Length, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    BlockVector<Length, BlockSize, Element_T, Scale_T, Bias_T>::~BlockVector()
    {
        storageElement.free();
        storageScale.free();
        storageBias.free();
    }

    // ===== Accessors =====
    template<int Length, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr Element_T* BlockVector<Length, BlockSize, Element_T, Scale_T, Bias_T>::elements() noexcept
    {
        return storageElement.ptr();
    }
    template<int Length, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr const Element_T* BlockVector<Length, BlockSize, Element_T, Scale_T, Bias_T>::elements() const noexcept
    {
        return storageElement.ptr();
    }
    template<int Length, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr Scale_T* BlockVector<Length, BlockSize, Element_T, Scale_T, Bias_T>::scales() noexcept
    {
        return storageScale.ptr();
    }
    template<int Length, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr const Scale_T* BlockVector<Length, BlockSize, Element_T, Scale_T, Bias_T>::scales() const noexcept
    {
        return storageScale.ptr();
    }
    template<int Length, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr Bias_T* BlockVector<Length, BlockSize, Element_T, Scale_T, Bias_T>::biases() noexcept
    {
        return storageBias.ptr();
    }
    template<int Length, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr const Bias_T* BlockVector<Length, BlockSize, Element_T, Scale_T, Bias_T>::biases() const noexcept
    {
        return storageBias.ptr();
    }

    // ===== Size and block count =====
    template<int Length, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr std::size_t BlockVector<Length, BlockSize, Element_T, Scale_T, Bias_T>::size() const noexcept
    {
        return static_cast<std::size_t>(Length);
    }
    template<int Length, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr std::size_t BlockVector<Length, BlockSize, Element_T, Scale_T, Bias_T>::blockCount() const noexcept
    {
        return static_cast<std::size_t>(Length / BlockSize);
    }

    // ===== Dot products =====
    template<int Length, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    template<typename Element_U, typename Scale_U, typename Bias_U>
    constexpr float BlockVector<Length, BlockSize, Element_T, Scale_T, Bias_T>::dot(const BlockVector<Length, BlockSize, Element_U, Scale_U, Bias_U>& other) const noexcept
    {
        // TODO: dequantisize and then call cblas dot
        // TODO: calculate bias seperately
        float a[Length], b[Length];
        for (int i = 0; i < Length; ++i)
        {
            a[i] = operator()(i);
            b[i] = other.operator()(i);
        }
        return cblas_sdot(Length, a, 1, b, 1);
    }

    template<int Length, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    template<typename Element_U, typename Scale_U, typename Bias_U>
    constexpr float BlockVector<Length, BlockSize, Element_T, Scale_T, Bias_T>::dot_manual(const BlockVector<Length, BlockSize, Element_U, Scale_U, Bias_U>& other) const noexcept
    {
        float result = 0.;
        for (int i = 0; i < Length / BlockSize; ++i)
        {
            float blockResult = 0;
            for (int j = i * BlockSize; j < (i + 1) * BlockSize; ++j)
            {
                blockResult += static_cast<float>(elements()[j]) * static_cast<float>(other.elements()[j]);
            }
            result += blockResult * storageScale[i] * other.storageScale[i];
            result += BlockSize * storageBias[i] * other.storageBias[i];
        }
        return result;
    }

    // ===== Value access =====
    template<int Length, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    constexpr float BlockVector<Length, BlockSize, Element_T, Scale_T, Bias_T>::operator()(std::size_t i) const noexcept
    {
        return static_cast<float>(storageElement[i]) * static_cast<float>(storageScale[i / BlockSize]) + static_cast<float>(storageBias[i / BlockSize]);
    }
}

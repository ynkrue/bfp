#pragma once

#include <bfp/quantization/QuantPolicy.h>
#include <bfp/storage/TensorData.h>
#include <bfp/Types.h>

#include <cstring>
#include <utility>

namespace bfp::tensor
{
    /**
     * \brief Owning container for a block-quantised vector.
     * \tparam ElementT Stored element type.
     * \details Wraps `storage::TensorData` and tracks logical size and block
     *      layout. Provides cloning support and lightweight aliasing helpers
     *      while preserving the ownership semantics of the underlying storage.
     */
    template<typename ElementT>
    class BlockVector
    {
    public:
        using value_type = ElementT;

        /// Construct an empty vector.
        BlockVector() = default;

        /**
         * \brief Construct a vector for the given layout.
         * \param length Logical element count.
         * \param blockSize Elements per block (must divide \p length).
         * \param memType Memory placement of the backing storage.
         */
        BlockVector(index_t length, index_t blockSize, bfp::MemoryType memType = bfp::MemoryType::HOST)
        {
            allocate(length, blockSize, memType);
        }

        /**
         * \brief Deep copy the contents of another vector.
         */
        BlockVector(const BlockVector& other)
        {
            assignFrom(other);
        }

        BlockVector& operator=(const BlockVector&) = delete;

        /// Move-construct by transferring ownership from another vector.
        BlockVector(BlockVector&& other) noexcept
        {
            moveFrom(std::move(other));
        }

        /// Move assignment transfers the underlying storage.
        BlockVector& operator=(BlockVector&& other) noexcept
        {
            if (this != &other)
            {
                release();
                moveFrom(std::move(other));
            }
            return *this;
        }

        /**
         * \brief Allocate storage for the specified vector layout.
         * \param length Logical element count.
         * \param blockSize Elements per block.
         * \param memType Target memory placement.
         */
        void allocate(index_t length, index_t blockSize, bfp::MemoryType memType = bfp::MemoryType::HOST)
        {
            release();
            length_ = length;
            blockSize_ = blockSize;
            // TODO: support padding when length is not divisible by block size.
            if (blockSize_ == 0 || length_ == 0)
            {
                return;
            }
            data_.allocate(length_ / blockSize_, blockSize_, memType);
        }

        /// Release all buffers and reset metadata.
        void release()
        {
            data_.reset();
            length_ = 0;
            blockSize_ = 0;
        }

        [[nodiscard]] index_t length() const noexcept { return length_; }
        [[nodiscard]] index_t block_size() const noexcept { return blockSize_; }
        [[nodiscard]] index_t blocks() const noexcept { return data_.blocks(); }

        /**
         * \brief Obtain a mutable view onto a block.
         * \param blockId Zero-based block index.
         */
        [[nodiscard]] storage::BlockView<ElementT> block(index_t blockId) noexcept
        {
            return data_.view(blockId);
        }

        /**
         * \brief Create a lightweight alias sharing the backing storage.
         * \return A non-owning `BlockVector` view onto the same data.
         */
        [[nodiscard]] BlockVector alias() const noexcept
        {
            BlockVector view;
            view.length_ = length_;
            view.blockSize_ = blockSize_;
            view.data_ = data_.alias();
            return view;
        }

        /**
         * \brief Obtain a read-only view onto a block.
         * \param blockId Zero-based block index.
         */
        [[nodiscard]] storage::ConstBlockView<ElementT> block(index_t blockId) const noexcept
        {
            return data_.view(blockId);
        }

        void requantize([[maybe_unused]] const quantization::QuantPolicy& policy)
        {
            // TODO: implement block-wise requantization once quantizer logic is available.
        }

    private:
        void assignFrom(const BlockVector& other)
        {
            allocate(other.length_, other.blockSize_, other.data_.values().memType());

            const auto bytes = other.blocks() * other.blockSize_ * sizeof(ElementT);
            if (bytes > 0)
            {
                // TODO: handle device-resident tensors without host memcpy.
                std::memcpy(data_.values().ptr(), other.data_.values().ptr(), bytes);
            }

            if (other.blocks() > 0)
            {
                std::memcpy(data_.scales().ptr(), other.data_.scales().ptr(), other.blocks() * sizeof(bfp::scalar::scale_t));
                std::memcpy(data_.biases().ptr(), other.data_.biases().ptr(), other.blocks() * sizeof(bfp::scalar::bias_t));
            }
        }

        void moveFrom(BlockVector&& other) noexcept
        {
            length_ = other.length_;
            blockSize_ = other.blockSize_;
            data_ = std::move(other.data_);

            other.length_ = 0;
            other.blockSize_ = 0;
        }

        index_t length_ = 0;
        index_t blockSize_ = 0;
        storage::TensorData<ElementT> data_;
    };
}


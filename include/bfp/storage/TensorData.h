#pragma once

#include "bfp/Memory.h"
#include "bfp/storage/BlockView.h"
#include "bfp/Types.h"

#include <cstddef>
#include <span>
#include <utility>

namespace bfp::storage
{
    /**
     * \brief Owning storage for block-structured tensor data.
     * \tparam T Element type stored inside each block.
     * \details Encapsulates contiguous value storage and the associated per-block
     *      scale and bias buffers. The class manages ownership of the memory and
     *      exposes lightweight views for non-owning access.
     */
    template<typename T>
    class TensorData
    {
    public:
        using value_type = T;

        /// Default constructor leaves the storage empty.
        TensorData() = default;

        /**
         * \brief Construct storage with the given block layout.
         * \param blocks Number of logical blocks in the tensor.
         * \param block_size Number of elements per block.
         * \param memType Memory placement of the underlying buffers.
         */
        TensorData(std::size_t blocks, std::size_t block_size, bfp::MemoryType memType = bfp::MemoryType::HOST)
            : values_(block_size == 0 || blocks == 0
                          ? bfp::Memory<T>::null(memType)
                          : bfp::Memory<T>::alloc(blocks * block_size, memType)),
              scales_(blocks == 0 ? bfp::Memory<bfp::scalar::scale_t>::null(memType)
                                  : bfp::Memory<bfp::scalar::scale_t>::alloc(blocks, memType)),
              biases_(blocks == 0 ? bfp::Memory<bfp::scalar::bias_t>::null(memType)
                                  : bfp::Memory<bfp::scalar::bias_t>::alloc(blocks, memType)),
              blocks_(blocks),
              block_size_(block_size)
        {
        }

        ~TensorData()
        {
            release();
        }

        /// Reset the storage and release all owned buffers.
        void reset()
        {
            release();
        }

        TensorData(const TensorData&) = delete;
        TensorData& operator=(const TensorData&) = delete;

        TensorData(TensorData&& other) noexcept
        {
            moveFrom(std::move(other));
        }

        /**
         * \brief Create a lightweight view that aliases the underlying buffers.
         * \return A non-owning `TensorData` referencing the same memory.
         */
        [[nodiscard]] TensorData alias() const noexcept
        {
            TensorData view;
            view.values_ = values_.makeAlias();
            view.scales_ = scales_.makeAlias();
            view.biases_ = biases_.makeAlias();
            view.blocks_ = blocks_;
            view.block_size_ = block_size_;
            return view;
        }

        /// Move assignment transfers ownership from another storage object.
        TensorData& operator=(TensorData&& other) noexcept
        {
            if (this != &other)
            {
                release();
                moveFrom(std::move(other));
            }
            return *this;
        }

        /**
         * \brief Allocate buffers for the requested block configuration.
         * \param blocks Number of blocks to materialise.
         * \param block_size Number of elements stored in each block.
         * \param memType Target memory placement.
         */
        void allocate(std::size_t blocks, std::size_t block_size, bfp::MemoryType memType = bfp::MemoryType::HOST)
        {
            if (blocks == 0 || block_size == 0)
            {
                release();
                return;
            }
            *this = TensorData(blocks, block_size, memType);
        }

        [[nodiscard]] std::size_t blocks() const noexcept { return blocks_; }
        [[nodiscard]] std::size_t block_size() const noexcept { return block_size_; }

        /**
         * \brief Obtain a mutable view onto a specific block.
         * \param block_id Zero-based block index.
         */
        [[nodiscard]] BlockView<T> view(std::size_t block_id) noexcept
        {
            return {block_span(block_id), scales_.ptr() + block_id, biases_.ptr() + block_id};
        }

        /**
         * \brief Obtain a read-only view onto a specific block.
         * \param block_id Zero-based block index.
         */
        [[nodiscard]] ConstBlockView<T> view(std::size_t block_id) const noexcept
        {
            return {block_span(block_id), scales_.ptr() + block_id, biases_.ptr() + block_id};
        }

        [[nodiscard]] std::span<T> block_span(std::size_t block_id) noexcept
        {
            return {values_.ptr() + block_id * block_size_, block_size_};
        }

        [[nodiscard]] std::span<const T> block_span(std::size_t block_id) const noexcept
        {
            return {values_.ptr() + block_id * block_size_, block_size_};
        }

        [[nodiscard]] bfp::Memory<T>& values() noexcept { return values_; }
        [[nodiscard]] const bfp::Memory<T>& values() const noexcept { return values_; }

        [[nodiscard]] bfp::Memory<bfp::scalar::scale_t>& scales() noexcept { return scales_; }
        [[nodiscard]] const bfp::Memory<bfp::scalar::scale_t>& scales() const noexcept { return scales_; }

        [[nodiscard]] bfp::Memory<bfp::scalar::bias_t>& biases() noexcept { return biases_; }
        [[nodiscard]] const bfp::Memory<bfp::scalar::bias_t>& biases() const noexcept { return biases_; }

    private:
        void release()
        {
            values_.free();
            scales_.free();
            biases_.free();
            blocks_ = 0;
            block_size_ = 0;
        }

        void moveFrom(TensorData&& other) noexcept
        {
            values_ = std::move(other.values_);
            scales_ = std::move(other.scales_);
            biases_ = std::move(other.biases_);
            blocks_ = other.blocks_;
            block_size_ = other.block_size_;

            other.blocks_ = 0;
            other.block_size_ = 0;
        }

        bfp::Memory<T> values_;
        bfp::Memory<bfp::scalar::scale_t> scales_;
        bfp::Memory<bfp::scalar::bias_t> biases_;
        std::size_t blocks_ = 0;
        std::size_t block_size_ = 0;
    };
}

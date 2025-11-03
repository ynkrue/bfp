#pragma once

#include <bfp/quantization/QuantPolicy.h>
#include <bfp/storage/TensorData.h>
#include <bfp/Types.h>

#include <cstring>
#include <cstddef>
#include <utility>

namespace bfp::tensor
{
    /**
     * \brief Owning container for a block-quantised matrix.
     * \tparam ElementT Stored element type.
     * \details Manages block-wise storage via `storage::TensorData` while
     *      tracking the logical matrix shape and block configuration. Supports
     *      cloning and aliasing with the same ownership semantics as the
     *      underlying storage.
     */
    template<typename ElementT>
    class BlockMatrix
    {
    public:
        using value_type = ElementT;

        /// Construct an empty matrix.
        BlockMatrix() = default;

        /**
         * \brief Construct a matrix with the given layout.
         * \param rows Logical row count.
         * \param cols Logical column count.
         * \param blockRows Rows per block.
         * \param blockCols Columns per block.
         * \param memType Memory placement.
         */
        BlockMatrix(bfp::index_t rows, bfp::index_t cols,
                    bfp::index_t blockRows, bfp::index_t blockCols,
                    bfp::MemoryType memType = bfp::MemoryType::HOST)
        {
            allocate(rows, cols, blockRows, blockCols, memType);
        }

        /**
         * \brief Deep copy the contents of another matrix.
         */
        BlockMatrix(const BlockMatrix& other)
        {
            assignFrom(other);
        }

        BlockMatrix& operator=(const BlockMatrix&) = delete;

        /// Move-construct by transferring ownership from another matrix.
        BlockMatrix(BlockMatrix&& other) noexcept
        {
            moveFrom(std::move(other));
        }

        /// Move assignment transfers storage ownership.
        BlockMatrix& operator=(BlockMatrix&& other) noexcept
        {
            if (this != &other)
            {
                release();
                moveFrom(std::move(other));
            }
            return *this;
        }

        /**
         * \brief Allocate storage for the specified matrix layout.
         * \param rows Logical row count.
         * \param cols Logical column count.
         * \param blockRows Rows per block.
         * \param blockCols Columns per block.
         * \param memType Memory placement.
         */
        void allocate(bfp::index_t rows, bfp::index_t cols,
                       bfp::index_t blockRows, bfp::index_t blockCols,
                       bfp::MemoryType memType = bfp::MemoryType::HOST)
        {
            release();
            rows_ = rows;
            cols_ = cols;
            blockRows_ = blockRows;
            blockCols_ = blockCols;

            rowBlockCount_ = rows_ / blockRows_;
            colBlockCount_ = cols_ / blockCols_;

            // TODO: support padding for shapes that are not block aligned.
            const bfp::index_t blockSize = blockRows_ * blockCols_;
            if (blockSize == 0 || rowBlockCount_ == 0 || colBlockCount_ == 0)
            {
                return;
            }
            const auto blockCount = static_cast<std::size_t>(rowBlockCount_) * static_cast<std::size_t>(colBlockCount_);
            const auto blockSizeElements = static_cast<std::size_t>(blockSize);
            data_.allocate(blockCount, blockSizeElements, memType);
        }

        /// Release all buffers and reset metadata.
        void release()
        {
            data_.reset();
            rows_ = 0;
            cols_ = 0;
            blockRows_ = 0;
            blockCols_ = 0;
            rowBlockCount_ = 0;
            colBlockCount_ = 0;
        }

        [[nodiscard]] bfp::index_t rows() const noexcept { return rows_; }
        [[nodiscard]] bfp::index_t cols() const noexcept { return cols_; }
        [[nodiscard]] bfp::index_t block_rows() const noexcept { return blockRows_; }
        [[nodiscard]] bfp::index_t block_cols() const noexcept { return blockCols_; }
        [[nodiscard]] bfp::index_t row_blocks() const noexcept { return rowBlockCount_; }
        [[nodiscard]] bfp::index_t col_blocks() const noexcept { return colBlockCount_; }

        /**
         * \brief Obtain a mutable view onto the requested block.
         * \param rowBlock Zero-based block row index.
         * \param colBlock Zero-based block column index.
         */
        [[nodiscard]] bfp::storage::BlockView<ElementT> block(bfp::index_t rowBlock, bfp::index_t colBlock) noexcept
        {
            return data_.view(static_cast<std::size_t>(linearIndex(rowBlock, colBlock)));
        }

        /**
         * \brief Create a lightweight alias sharing the same buffers.
         * \return A non-owning `BlockMatrix` referencing the data.
         */
        [[nodiscard]] BlockMatrix alias() const noexcept
        {
            BlockMatrix view;
            view.rows_ = rows_;
            view.cols_ = cols_;
            view.blockRows_ = blockRows_;
            view.blockCols_ = blockCols_;
            view.rowBlockCount_ = rowBlockCount_;
            view.colBlockCount_ = colBlockCount_;
            view.data_ = data_.alias();
            return view;
        }

        /**
         * \brief Obtain a read-only view onto the requested block.
         * \param rowBlock Zero-based block row index.
         * \param colBlock Zero-based block column index.
         */
        [[nodiscard]] bfp::storage::ConstBlockView<ElementT> block(bfp::index_t rowBlock, bfp::index_t colBlock) const noexcept
        {
            return data_.view(static_cast<std::size_t>(linearIndex(rowBlock, colBlock)));
        }

        void requantize([[maybe_unused]] const quantization::QuantPolicy& policy)
        {
            // TODO: implement block-wise requantization for matrices.
        }

        BlockMatrix transpose_view() const
        {
            // TODO: create a lightweight view without copying by sharing tensor data.
            return BlockMatrix{};
        }

    private:
        void assignFrom(const BlockMatrix& other)
        {
            allocate(other.rows_, other.cols_, other.blockRows_, other.blockCols_, other.data_.values().memType());

            const auto blockCount = static_cast<std::size_t>(other.rowBlockCount_) * static_cast<std::size_t>(other.colBlockCount_);
            const auto blockSizeElements = static_cast<std::size_t>(other.blockRows_) * static_cast<std::size_t>(other.blockCols_);
            const auto bytes = blockCount * blockSizeElements * sizeof(ElementT);
            if (bytes > 0)
            {
                // TODO: handle device-resident tensors without host memcpy.
                std::memcpy(data_.values().ptr(), other.data_.values().ptr(), bytes);
            }

            if (blockCount > 0)
            {
                std::memcpy(data_.scales().ptr(), other.data_.scales().ptr(), blockCount * sizeof(bfp::scalar::scale_t));
                std::memcpy(data_.biases().ptr(), other.data_.biases().ptr(), blockCount * sizeof(bfp::scalar::bias_t));
            }
        }

        void moveFrom(BlockMatrix&& other) noexcept
        {
            rows_ = other.rows_;
            cols_ = other.cols_;
            blockRows_ = other.blockRows_;
            blockCols_ = other.blockCols_;
            rowBlockCount_ = other.rowBlockCount_;
            colBlockCount_ = other.colBlockCount_;
            data_ = std::move(other.data_);

            other.rows_ = 0;
            other.cols_ = 0;
            other.blockRows_ = 0;
            other.blockCols_ = 0;
            other.rowBlockCount_ = 0;
            other.colBlockCount_ = 0;
        }

        [[nodiscard]] bfp::index_t linearIndex(bfp::index_t rowBlock, bfp::index_t colBlock) const noexcept
        {
            return rowBlock * colBlockCount_ + colBlock;
        }

        bfp::index_t rows_ = 0;
        bfp::index_t cols_ = 0;
        bfp::index_t blockRows_ = 0;
        bfp::index_t blockCols_ = 0;
        bfp::index_t rowBlockCount_ = 0;
        bfp::index_t colBlockCount_ = 0;
        bfp::storage::TensorData<ElementT> data_;
    };
}

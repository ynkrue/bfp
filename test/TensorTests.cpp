#include <bfp/Memory.h>
#include <bfp/Types.h>
#include <bfp/storage/TensorData.h>
#include <bfp/tensor/BlockVector.h>
#include <bfp/tensor/BlockMatrix.h>

#include <algorithm>
#include <numeric>
#include <vector>

TEST(TensorDataTest, AllocateAndView)
{
    bfp::storage::TensorData<float> data;
    data.allocate(3, 4, bfp::MemoryType::HOST);

    ASSERT_EQ(data.blocks(), 3);
    ASSERT_EQ(data.block_size(), 4);

    auto view = data.view(1);
    ASSERT_EQ(view.values.size(), 4);

    std::iota(view.values.begin(), view.values.end(), 10.0f);
    *view.scale = 2.0f;
    *view.bias = -0.5f;

    auto constView = static_cast<const bfp::storage::TensorData<float>&>(data).view(1);
    EXPECT_FLOAT_EQ(*constView.scale, 2.0f);
    EXPECT_FLOAT_EQ(*constView.bias, -0.5f);

    std::vector<float> actual(constView.values.begin(), constView.values.end());
    EXPECT_EQ(actual, (std::vector<float>{10.0f, 11.0f, 12.0f, 13.0f}));
}

TEST(BlockVectorTest, CopyAndMoveSemantics)
{
    constexpr bfp::index_t length = 8;
    constexpr bfp::index_t blockSize = 4;

    bfp::tensor::BlockVector<float> vec(length, blockSize, bfp::MemoryType::HOST);

    auto block0 = vec.block(0);
    auto block1 = vec.block(1);
    std::iota(block0.values.begin(), block0.values.end(), 1.0f);
    std::iota(block1.values.begin(), block1.values.end(), 5.0f);
    *block0.scale = 1.0f;
    *block1.scale = 2.0f;

    auto copy = vec;
    EXPECT_EQ(copy.length(), vec.length());
    EXPECT_EQ(copy.blocks(), vec.blocks());

    auto copyBlock1 = copy.block(1);
    auto originalBlock1 = vec.block(1);
    EXPECT_NE(copyBlock1.values.data(), originalBlock1.values.data());
    std::vector<float> copied(copyBlock1.values.begin(), copyBlock1.values.end());
    EXPECT_EQ(copied, (std::vector<float>{5.0f, 6.0f, 7.0f, 8.0f}));
    EXPECT_FLOAT_EQ(*copyBlock1.scale, 2.0f);

    auto moved = std::move(copy);
    EXPECT_EQ(moved.length(), length);
    EXPECT_EQ(moved.blocks(), 2);
    EXPECT_EQ(copy.length(), 0);
    EXPECT_EQ(copy.blocks(), 0);
}

TEST(BlockVectorTest, AliasSharesStorage)
{
    constexpr bfp::index_t length = 8;
    constexpr bfp::index_t blockSize = 4;

    bfp::tensor::BlockVector<float> vec(length, blockSize, bfp::MemoryType::HOST);
    auto alias = vec.alias();

    auto vecBlock = vec.block(0);
    auto aliasBlock = alias.block(0);
    EXPECT_EQ(vecBlock.values.data(), aliasBlock.values.data());

    std::iota(vecBlock.values.begin(), vecBlock.values.end(), 1.0f);
    EXPECT_EQ(aliasBlock.values[2], 3.0f);

    *vecBlock.scale = 1.25f;
    EXPECT_FLOAT_EQ(*aliasBlock.scale, 1.25f);
}

TEST(BlockMatrixTest, AllocateBlocks)
{
    constexpr bfp::index_t rows = 8;
    constexpr bfp::index_t cols = 8;
    constexpr bfp::index_t blockRows = 4;
    constexpr bfp::index_t blockCols = 4;

    bfp::tensor::BlockMatrix<float> mat(rows, cols, blockRows, blockCols, bfp::MemoryType::HOST);

    ASSERT_EQ(mat.row_blocks(), 2);
    ASSERT_EQ(mat.col_blocks(), 2);

    auto block = mat.block(1, 0);
    ASSERT_EQ(block.values.size(), static_cast<std::size_t>(blockRows * blockCols));
    std::iota(block.values.begin(), block.values.end(), 0.0f);
    *block.scale = 3.0f;
    *block.bias = 0.25f;

    auto constBlock = static_cast<const bfp::tensor::BlockMatrix<float>&>(mat).block(1, 0);
    EXPECT_FLOAT_EQ(*constBlock.scale, 3.0f);
    EXPECT_FLOAT_EQ(*constBlock.bias, 0.25f);
}

TEST(BlockMatrixTest, AliasSharesStorage)
{
    constexpr bfp::index_t rows = 8;
    constexpr bfp::index_t cols = 8;
    constexpr bfp::index_t blockRows = 4;
    constexpr bfp::index_t blockCols = 4;

    bfp::tensor::BlockMatrix<float> mat(rows, cols, blockRows, blockCols, bfp::MemoryType::HOST);
    auto alias = mat.alias();

    auto matBlock = mat.block(0, 0);
    auto aliasBlock = alias.block(0, 0);
    EXPECT_EQ(matBlock.values.data(), aliasBlock.values.data());

    std::iota(matBlock.values.begin(), matBlock.values.end(), 0.0f);
    EXPECT_EQ(aliasBlock.values[5], 5.0f);

    *matBlock.bias = -0.75f;
    EXPECT_FLOAT_EQ(*aliasBlock.bias, -0.75f);
}

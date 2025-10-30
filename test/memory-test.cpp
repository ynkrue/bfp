#include "bfp/memory.h"

using namespace bfp;

class MemoryTest : public testing::Test
{
public:
    Handler handler{};
};

TEST_F(MemoryTest, AllocFree)
{
    Memory<float> mem = Memory<float>::alloc(10, MemoryType::HOST);

    static_assert(std::same_as<Memory<float>::value_t, float>);

    EXPECT_EQ(mem.capacity(), 10);
    EXPECT_EQ(mem.capacityBytes(), 10 * sizeof(float));
    EXPECT_TRUE(mem.isOnwer());
    EXPECT_EQ(mem.memType(), MemoryType::HOST);

    mem.free();
}

#ifdef BFP_CUDA_ENABLED
TEST_F(MemoryTest, DeviceAllocFree)
{
    Memory<float> mem = Memory<float>::alloc(10, MemoryType::DEVICE);

    static_assert(std::same_as<Memory<float>::value_t, float>);

    EXPECT_EQ(mem.capacity(), 10);
    EXPECT_EQ(mem.capacityBytes(), 10 * sizeof(float));
    EXPECT_TRUE(mem.isOnwer());
    EXPECT_EQ(mem.memType(), MemoryType::DEVICE);

    mem.free();
}
#endif

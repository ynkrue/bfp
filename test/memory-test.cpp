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

TEST_F(MemoryTest, DocsExample1)
{
    Memory<float> buff1 = Memory<float>::alloc(10); // ptr1
    Memory<float> buff2 = Memory<float>::alloc(12); // ptr2

    buff2.free();              // free ptr2
    buff2 = buff1.makeAlias(); // buff1 still owns ptr1

    buff2.free(); // nop since buff2 only references ptr1
    buff1.free(); // frees ptr1
}

// TEST_F(MemoryTest, DocsNonExample1)
// {
//     Memory<float> buff1 = Memory<float>::alloc(10); // ptr1
//     Memory<float> buff2 = Memory<float>::alloc(12); // ptr2
//
//     buff2 = buff1; // Memory leak we can't free ptr2 anymore
//
//     // Now there are 2 owners of ptr1
//
//     buff2.free();
//     buff1.free(); // double free of ptr1
// }

#if BFP_CUDA_ENABLED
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

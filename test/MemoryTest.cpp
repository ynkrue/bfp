#include "bfp/Memory.h"

#include <gmock/gmock.h>

using namespace testing;
using namespace bfp;

/**
 * @brief Checks if a bfp::Memory<T> object is the owner of its pointer.
 */
MATCHER(IsOwner, "")
{
    // 'arg' is the bfp::Memory object being tested
    *result_listener << (arg.isOwner() ? "is an owner" : "is not an owner (alias)");
    return arg.isOwner();
}

/**
 * @brief Checks if a bfp::Memory<T> object is *not* the owner (i.e., it's an alias).
 */
MATCHER(IsNotOwner, "")
{
    *result_listener << (arg.isOwner() ? "is an owner" : "is not an owner (alias)");
    return !arg.isOwner();
}

/**
 * @brief Checks if a bfp::Memory<T> object has a specific capacity
 * and a consistent pointer state.
 *
 * Enforces the rules:
 * - capacity > 0 implies ptr != nullptr
 * - capacity == 0 implies ptr == nullptr
 *
 * @param expected_capacity The capacity to check for.
 */
MATCHER_P(HasCapacity, expected_capacity, "")
{
    // Check 1: Capacity must match
    if (arg.capacity() != static_cast<size_t>(expected_capacity))
    {
        *result_listener << "has capacity " << arg.capacity()
                         << " (expected " << expected_capacity << ")";
        return false;
    }

    // Check 2: Pointer consistency
    if (expected_capacity > 0)
    {
        // We expect capacity > 0, so ptr must NOT be null
        if (arg.ptr() == nullptr)
        {
            *result_listener << "has capacity " << expected_capacity
                             << ", but ptr is null (expected non-null)";
            return false;
        }
    }
    else
    {
        // We expect capacity == 0, so ptr MUST be null
        if (arg.ptr() != nullptr)
        {
            *result_listener << "has capacity 0, but ptr is " << arg.ptr()
                             << " (expected null)";
            return false;
        }
    }

    // On success, provide a clear message (which is helpful for Not() matchers)
    *result_listener << "has capacity " << expected_capacity
                     << " and a " << (expected_capacity > 0 ? "non-null" : "null")
                     << " pointer";
    return true;
}

/**
 * @brief Checks if a bfp::Memory<T> object points to nullptr AND has capacity 0.
 *
 * This is useful for checking objects that have been nulled,
 * without respect to their ownership status.
 */
MATCHER(MemIsNull, "")
{
    bool isNull = (arg.ptr() == nullptr) && (arg.capacity() == 0);

    if (!isNull)
    {
        *result_listener << "is not null (ptr=" << arg.ptr()
                         << ", capacity=" << arg.capacity() << ")";
    }
    return isNull;
}

MATCHER(MemNotNull, "")
{
    bool isNonNull = (arg.ptr() != nullptr) && (arg.capacity() > 0);

    if (!isNonNull)
    {
        *result_listener << "is null or has zero capacity (ptr=" << arg.ptr()
                         << ", capacity=" << arg.capacity() << ")";
    }
    return isNonNull;
}

class MemoryTest : public testing::Test
{
public:
    bfp::Handler handler{};
};

TEST_F(MemoryTest, AllocFree)
{
    auto mem = bfp::Memory<float>::alloc(10, bfp::MemoryType::HOST);

    static_assert(std::same_as<bfp::Memory<float>::value_t, float>);

    EXPECT_THAT(mem, AllOf(HasCapacity(10), IsOwner()));
    EXPECT_EQ(mem.capacityBytes(), 10 * sizeof(float));
    EXPECT_EQ(mem.memType(), bfp::MemoryType::HOST);

    mem.free();

    EXPECT_THAT(mem, AllOf(MemIsNull(), IsNotOwner()));
}

TEST_F(MemoryTest, AllocFreeAsync)
{
    auto mem = bfp::Memory<float>::allocAsync(handler, 10, bfp::MemoryType::HOST);

    static_assert(std::same_as<bfp::Memory<float>::value_t, float>);

    EXPECT_EQ(mem.capacity(), 10);
    EXPECT_EQ(mem.capacityBytes(), 10 * sizeof(float));
    EXPECT_TRUE(mem.isOwner());
    EXPECT_EQ(mem.memType(), bfp::MemoryType::HOST);

    Event freeFinished{};
    mem.freeAsync(handler);
    handler.getStream().record(freeFinished);

    freeFinished.wait();

    EXPECT_THAT(mem, AllOf(MemIsNull(), IsNotOwner()));
}

TEST_F(MemoryTest, FreeNonOwnedMemoryResetsMem)
{
    auto buff1 = bfp::Memory<float>::alloc(10);
    auto buff2 = buff1.makeAlias();

    buff2.free();

    EXPECT_THAT(buff2, AllOf(MemIsNull(), IsNotOwner()));
    EXPECT_THAT(buff1, AllOf(HasCapacity(10), IsOwner()));

    buff1.free();
}

TEST_F(MemoryTest, FreeAsyncNonOwnedMemoryResetsMem)
{
    auto buff1 = bfp::Memory<float>::alloc(10);
    auto buff2 = buff1.makeAlias();

    Event freeFinished{};
    buff2.freeAsync(handler);
    handler.getStream().record(freeFinished);

    freeFinished.wait();

    EXPECT_THAT(buff2, AllOf(MemIsNull(), IsNotOwner()));
    EXPECT_THAT(buff1, AllOf(HasCapacity(10), IsOwner()));

    buff1.free();
}

TEST_F(MemoryTest, DocsExample1)
{
    auto buff1 = bfp::Memory<float>::alloc(10); // ptr1
    auto buff2 = bfp::Memory<float>::alloc(12); // ptr2

    buff2.free();              // free ptr2
    buff2 = buff1.makeAlias(); // buff1 still owns ptr1

    buff2.free(); // nop since buff2 only references ptr1
    buff1.free(); // frees ptr1
}

class TestBase
{
};

class TestDerived : public TestBase
{
};

TEST_F(MemoryTest, MoveToBaseClassPointer)
{
    Memory<TestDerived> mem1 = Memory<TestDerived>::alloc(10);
    Memory<TestBase> mem2(std::move(mem1));

    EXPECT_THAT(mem1, AllOf(MemIsNull(), IsNotOwner()));
    EXPECT_THAT(mem2, AllOf(HasCapacity(10), IsOwner()));

    mem1.free();
    mem2.free();
}

TEST_F(MemoryTest, MoveOpToBaseClassPointer)
{
    Memory<TestBase> memOwner = Memory<TestDerived>::alloc(3);
    Memory<TestDerived> mem1 = Memory<TestDerived>::alloc(10);
    Memory<TestBase> mem2 = memOwner.makeAlias();

    EXPECT_TRUE(memOwner.isOwner());
    EXPECT_TRUE(mem1.isOwner());
    EXPECT_FALSE(mem2.isOwner());

    mem2 = std::move(mem1);

    EXPECT_THAT(mem1, AllOf(IsNotOwner(), MemIsNull()));
    EXPECT_THAT(mem2, AllOf(IsOwner(), HasCapacity(10)));
    EXPECT_THAT(memOwner, AllOf(IsOwner(), HasCapacity(3)));

    mem2.free();
    mem1.free();
    memOwner.free();
}

TEST_F(MemoryTest, Null)
{
    Memory<int> nullMem = Memory<int>::null();
    EXPECT_THAT(nullMem, AllOf(IsNotOwner(), MemIsNull()));
    EXPECT_TRUE(nullMem.isNull());

    Memory<int> nonNull = Memory<int>::alloc(2);
    EXPECT_FALSE(nonNull.isNull());
    nonNull.free();
}

TEST_F(MemoryTest, MakeAliasSubRegion)
{
    Memory<int> mem = Memory<int>::alloc(20);
    for (size_t i = 0; i < mem.capacity(); i++)
    {
        mem[i] = i;
    }

    auto fullAlias = mem.makeAlias(0, -1);
    auto backHalf = mem.makeAlias(10, -1);
    auto middle = mem.makeAlias(5, 7);

    EXPECT_THAT(fullAlias, AllOf(HasCapacity(20), IsNotOwner()));
    EXPECT_THAT(backHalf, AllOf(HasCapacity(10), IsNotOwner()));
    EXPECT_THAT(middle, AllOf(HasCapacity(7), IsNotOwner()));

    for (size_t i = 0; i < fullAlias.capacity(); i++)
    {
        EXPECT_EQ(fullAlias[i], static_cast<int>(i));
    }

    for (size_t i = 0; i < backHalf.capacity(); i++)
    {
        EXPECT_EQ(backHalf[i], static_cast<int>(i + 10));
    }

    for (size_t i = 0; i < middle.capacity(); i++)
    {
        EXPECT_EQ(middle[i], static_cast<int>(i + 5));
    }

    middle.free();
    backHalf.free();
    fullAlias.free();
    mem.free();
}

TEST_F(MemoryTest, CopyTo)
{
    Memory<double> source = Memory<double>::alloc(1024);
    for (size_t i = 0; i < source.capacity(); i++)
    {
        source[i] = static_cast<double>(i) / source.capacity();
    }

    Memory<double> dest = Memory<double>::alloc(1024);
    source.copyTo(dest);

    for (size_t i = 0; i < dest.capacity(); i++)
    {
        EXPECT_EQ(source[i], dest[i]);
    }

    dest.free();
    source.free();
}

TEST_F(MemoryTest, CopyToAsync)
{
    Memory<double> source = Memory<double>::alloc(1024);
    for (size_t i = 0; i < source.capacity(); i++)
    {
        source[i] = static_cast<double>(i) / source.capacity();
    }

    Memory<double> dest = Memory<double>::alloc(1024);
    source.copyToAsync(handler, dest);

    Event syncEvent{};
    handler.getStream().record(syncEvent);
    syncEvent.wait();

    for (size_t i = 0; i < dest.capacity(); i++)
    {
        EXPECT_EQ(source[i], dest[i]);
    }

    dest.free();
    source.free();
}

TEST_F(MemoryTest, ReinterpretMove)
{
    auto data = Memory<uint64_t>::alloc(13);
    auto data32 = data.reinterpretMove<uint32_t>();

    EXPECT_THAT(data, AllOf(MemIsNull(), IsNotOwner()));
    EXPECT_THAT(data32, AllOf(HasCapacity(26), IsOwner()));

    data32.free();
    data.free();
}

TEST_F(MemoryTest, ReinterpretAlias)
{
    auto data = Memory<uint64_t>::alloc(13);
    const auto dataAlias = data.makeAlias();
    auto data32 = dataAlias.reinterpretAlias<uint32_t>();

    EXPECT_THAT(data, AllOf(HasCapacity(13), IsOwner()));
    EXPECT_THAT(dataAlias, AllOf(HasCapacity(13), IsNotOwner()));
    EXPECT_THAT(data32, AllOf(HasCapacity(26), IsNotOwner()));
    EXPECT_EQ(reinterpret_cast<void*>(data.ptr()), reinterpret_cast<void*>(data32.ptr()));

    data32.free();
    data.free();
}

TEST_F(MemoryTest, ReallocBigger)
{
    auto mem = bfp::Memory<int>::alloc(5);

    for (size_t i = 0; i < mem.capacity(); i++)
    {
        mem[i] = static_cast<int>(i);
    }

    mem.realloc(10);

    EXPECT_THAT(mem, AllOf(HasCapacity(10), IsOwner()));

    for (size_t i = 0; i < 5; i++)
    {
        EXPECT_EQ(mem[i], static_cast<int>(i));
    }

    mem.free();
}

TEST_F(MemoryTest, ReallocSmaller)
{
    auto mem = bfp::Memory<int>::alloc(10);

    for (size_t i = 0; i < mem.capacity(); i++)
    {
        mem[i] = static_cast<int>(i);
    }

    mem.realloc(5);

    EXPECT_THAT(mem, AllOf(HasCapacity(5), IsOwner()));

    for (size_t i = 0; i < 5; i++)
    {
        EXPECT_EQ(mem[i], static_cast<int>(i));
    }

    mem.free();
}

TEST_F(MemoryTest, ReallocAsyncBigger)
{
    auto mem = bfp::Memory<int>::alloc(5);

    for (size_t i = 0; i < mem.capacity(); i++)
    {
        mem[i] = static_cast<int>(i);
    }

    mem.reallocAsync(handler, 10);

    EXPECT_THAT(mem, AllOf(HasCapacity(10), IsOwner()));

    Event syncEvent{};
    handler.getStream().record(syncEvent);
    syncEvent.wait();

    for (size_t i = 0; i < 5; i++)
    {
        EXPECT_EQ(mem[i], static_cast<int>(i));
    }

    mem.free();
}

TEST_F(MemoryTest, ReallocAsyncSmaller)
{
    auto mem = bfp::Memory<int>::alloc(10);

    for (size_t i = 0; i < mem.capacity(); i++)
    {
        mem[i] = static_cast<int>(i);
    }

    mem.reallocAsync(handler, 5);

    EXPECT_THAT(mem, AllOf(HasCapacity(5), IsOwner()));

    Event syncEvent{};
    handler.getStream().record(syncEvent);
    syncEvent.wait();

    for (size_t i = 0; i < 5; i++)
    {
        EXPECT_EQ(mem[i], static_cast<int>(i));
    }

    mem.free();
}

#if BFP_CUDA_ENABLED
TEST_F(MemoryTest, DeviceAllocFree)
{
    auto mem = bfp::Memory<float>::alloc(10, bfp::MemoryType::DEVICE);

    static_assert(std::same_as<bfp::Memory<float>::value_t, float>);

    EXPECT_EQ(mem.capacity(), 10);
    EXPECT_EQ(mem.capacityBytes(), 10 * sizeof(float));
    EXPECT_TRUE(mem.isOwner());
    EXPECT_EQ(mem.memType(), bfp::MemoryType::DEVICE);

    mem.free();

    EXPECT_THAT(mem, AllOf(MemIsNull(), IsNotOwner()));
}

TEST_F(MemoryTest, DeviceAllocFreeAsync)
{
    auto mem = bfp::Memory<float>::allocAsync(handler, 10, bfp::MemoryType::DEVICE);

    static_assert(std::same_as<bfp::Memory<float>::value_t, float>);

    EXPECT_EQ(mem.capacity(), 10);
    EXPECT_EQ(mem.capacityBytes(), 10 * sizeof(float));
    EXPECT_TRUE(mem.isOwner());
    EXPECT_EQ(mem.memType(), bfp::MemoryType::DEVICE);

    Event freeFinished{};
    mem.freeAsync(handler);
    handler.getStream().record(freeFinished);

    freeFinished.wait();

    EXPECT_THAT(mem, AllOf(MemIsNull(), IsNotOwner()));
}

TEST_F(MemoryTest, DeviceFreeNonOwnedMemoryResetsMem)
{
    bfp::Handler handler{};
    auto buff1 = bfp::Memory<float>::alloc(10, bfp::MemoryType::DEVICE);
    auto buff2 = buff1.makeAlias();

    buff2.free();

    EXPECT_THAT(buff2, AllOf(MemIsNull(), IsNotOwner()));
    EXPECT_THAT(buff1, AllOf(HasCapacity(10), IsOwner()));

    buff1.free();
}

TEST_F(MemoryTest, DeviceFreeAsyncNonOwnedMemoryResetsMem)
{
    auto buff1 = bfp::Memory<float>::alloc(10, bfp::MemoryType::DEVICE);
    auto buff2 = buff1.makeAlias();

    Event freeFinished{};
    buff2.freeAsync(handler);
    handler.getStream().record(freeFinished);

    freeFinished.wait();

    EXPECT_THAT(buff2, AllOf(MemIsNull(), IsNotOwner()));
    EXPECT_THAT(buff1, AllOf(HasCapacity(10), IsOwner()));

    buff1.free();
}

TEST_F(MemoryTest, DeviceCopyToHost)
{
    Memory<int8_t> source = Memory<int8_t>::alloc(1024, bfp::MemoryType::DEVICE);
    BFP_CUDA_CHECK(
        cudaMemset(source, 42, source.capacityBytes()));

    Memory<int8_t> dest = Memory<int8_t>::alloc(1024, bfp::MemoryType::HOST);
    source.copyTo(dest);

    for (size_t i = 0; i < dest.capacity(); i++)
    {
        EXPECT_EQ(dest[i], 42);
    }

    dest.free();
    source.free();
}

TEST_F(MemoryTest, HostToDeviceCopyTo)
{
    Memory<int8_t> source = Memory<int8_t>::alloc(1024, bfp::MemoryType::HOST);
    for (size_t i = 0; i < source.capacity(); i++)
    {
        source[i] = 37;
    }

    Memory<int8_t> dest = Memory<int8_t>::alloc(1024, bfp::MemoryType::DEVICE);
    source.copyTo(dest);

    Memory<int8_t> verify = Memory<int8_t>::alloc(1024, bfp::MemoryType::HOST);
    dest.copyTo(verify);

    for (size_t i = 0; i < verify.capacity(); i++)
    {
        EXPECT_EQ(verify[i], 37);
    }

    verify.free();
    dest.free();
    source.free();
}

TEST_F(MemoryTest, DeviceToDeviceCopyTo)
{
    Memory<int8_t> source = Memory<int8_t>::alloc(1024, bfp::MemoryType::DEVICE);
    BFP_CUDA_CHECK(
        cudaMemset(source, 55, source.capacityBytes()));

    Memory<int8_t> dest = Memory<int8_t>::alloc(1024, bfp::MemoryType::DEVICE);
    source.copyTo(dest);

    Memory<int8_t> verify = Memory<int8_t>::alloc(1024, bfp::MemoryType::HOST);
    dest.copyTo(verify);

    for (size_t i = 0; i < verify.capacity(); i++)
    {
        EXPECT_EQ(verify[i], 55);
    }

    verify.free();
    dest.free();
    source.free();
}

TEST_F(MemoryTest, DeviceToDeviceCopyToAsync)
{
    Memory<int8_t> source = Memory<int8_t>::alloc(1024, bfp::MemoryType::DEVICE);
    BFP_CUDA_CHECK(
        cudaMemset(source, 99, source.capacityBytes()));

    Memory<int8_t> dest = Memory<int8_t>::alloc(1024, bfp::MemoryType::DEVICE);
    source.copyToAsync(handler, dest);

    Event syncEvent{};
    handler.getStream().record(syncEvent);
    syncEvent.wait();

    Memory<int8_t> verify = Memory<int8_t>::alloc(1024, bfp::MemoryType::HOST);
    dest.copyTo(verify);

    for (size_t i = 0; i < verify.capacity(); i++)
    {
        EXPECT_EQ(verify[i], 99);
    }

    verify.free();
    dest.free();
    source.free();
}

TEST_F(MemoryTest, DeviceToHostCopyToAsync)
{
    Memory<int8_t> source = Memory<int8_t>::alloc(1024, bfp::MemoryType::DEVICE);
    BFP_CUDA_CHECK(
        cudaMemset(source, 123, source.capacityBytes()));

    Memory<int8_t> dest = Memory<int8_t>::alloc(1024, bfp::MemoryType::HOST);
    source.copyToAsync(handler, dest);

    Event syncEvent{};
    handler.getStream().record(syncEvent);
    syncEvent.wait();

    for (size_t i = 0; i < dest.capacity(); i++)
    {
        EXPECT_EQ(dest[i], 123);
    }

    dest.free();
    source.free();
}

TEST_F(MemoryTest, HostToDeviceCopyToAsync)
{
    Memory<int8_t> source = Memory<int8_t>::alloc(1024, bfp::MemoryType::HOST);
    for (size_t i = 0; i < source.capacity(); i++)
    {
        source[i] = 77;
    }

    Memory<int8_t> dest = Memory<int8_t>::alloc(1024, bfp::MemoryType::DEVICE);
    source.copyToAsync(handler, dest);

    Event syncEvent{};
    handler.getStream().record(syncEvent);
    syncEvent.wait();

    Memory<int8_t> verify = Memory<int8_t>::alloc(1024, bfp::MemoryType::HOST);
    dest.copyTo(verify);

    for (size_t i = 0; i < verify.capacity(); i++)
    {
        EXPECT_EQ(verify[i], 77);
    }

    verify.free();
    dest.free();
    source.free();
}

TEST_F(MemoryTest, DeviceReallocBigger)
{
    auto mem = bfp::Memory<uint8_t>::alloc(5, bfp::MemoryType::DEVICE);

    BFP_CUDA_CHECK(
        cudaMemset(mem, 7, mem.capacityBytes()));

    mem.realloc(10);

    EXPECT_THAT(mem, AllOf(HasCapacity(10), IsOwner()));

    Memory<uint8_t> verify = Memory<uint8_t>::alloc(10, bfp::MemoryType::HOST);
    mem.copyTo(verify);

    for (size_t i = 0; i < 5; i++)
    {
        EXPECT_EQ(verify[i], 7);
    }

    verify.free();
    mem.free();
}

TEST_F(MemoryTest, DeviceReallocSmaller)
{
    auto mem = bfp::Memory<uint8_t>::alloc(10, bfp::MemoryType::DEVICE);

    BFP_CUDA_CHECK(
        cudaMemset(mem, 18, mem.capacityBytes()));

    mem.realloc(5);

    EXPECT_THAT(mem, AllOf(HasCapacity(5), IsOwner()));

    Memory<uint8_t> verify = Memory<uint8_t>::alloc(5, bfp::MemoryType::HOST);
    mem.copyTo(verify);

    for (size_t i = 0; i < 5; i++)
    {
        EXPECT_EQ(verify[i], 18);
    }

    verify.free();
    mem.free();
}

TEST_F(MemoryTest, DeviceReallocAsyncBigger)
{
    auto mem = bfp::Memory<int8_t>::alloc(5, bfp::MemoryType::DEVICE);

    BFP_CUDA_CHECK(
        cudaMemset(mem, 13, mem.capacityBytes()));

    mem.reallocAsync(handler, 10);

    EXPECT_THAT(mem, AllOf(HasCapacity(10), IsOwner()));

    Event syncEvent{};
    handler.getStream().record(syncEvent);
    syncEvent.wait();

    Memory<int8_t> verify = Memory<int8_t>::alloc(10, bfp::MemoryType::HOST);
    mem.copyTo(verify);

    for (size_t i = 0; i < 5; i++)
    {
        EXPECT_EQ(verify[i], 13);
    }

    verify.free();
    mem.free();
}

TEST_F(MemoryTest, DeviceReallocAsyncSmaller)
{
    auto mem = bfp::Memory<int8_t>::alloc(10, bfp::MemoryType::DEVICE);

    BFP_CUDA_CHECK(
        cudaMemset(mem, 30, mem.capacityBytes()));

    mem.reallocAsync(handler, 5);

    EXPECT_THAT(mem, AllOf(HasCapacity(5), IsOwner()));

    Event syncEvent{};
    handler.getStream().record(syncEvent);
    syncEvent.wait();

    Memory<int8_t> verify = Memory<int8_t>::alloc(5, bfp::MemoryType::HOST);
    mem.copyTo(verify);

    for (size_t i = 0; i < 5; i++)
    {
        EXPECT_EQ(verify[i], 30);
    }

    verify.free();
    mem.free();
}

#endif

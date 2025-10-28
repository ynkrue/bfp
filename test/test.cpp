#include <gtest/gtest.h>

#include "bfp/hello.h"
#include "bfp/cu/hello.h"

TEST(Hello, Hello)
{
    bfp::hello();
}


#ifdef BFP_CUDA_ENABLED
TEST(VectorAddTest, Hello)
{
    namespace cu = bfp::cu;
    std::vector<double> a = {1.0, 2.0, 3.0};
    std::vector<double> b = {4.0, 5.0, 6.0};
    std::vector<double> c;

    cu::vectorAdd(a, b, c);

    ASSERT_EQ(c.size(), a.size());

    EXPECT_DOUBLE_EQ(c[0], 5.0);
    EXPECT_DOUBLE_EQ(c[1], 7.0);
    EXPECT_DOUBLE_EQ(c[2], 9.0);
}
#endif //BFP_CUDA_ENABLED

int main(int argc, char** argv)
{
    testing::InitGoogleTest(&argc, argv);

    return RUN_ALL_TESTS();
}

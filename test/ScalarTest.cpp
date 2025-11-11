#include "bfp/Types.h"

#include "bfp/scalar/Float8_E4M3.h"

using Float8_E4M3 = bfp::Float8_E4M3;

TEST(Scalar, FP32toFP8)
{
    {
        float a = 1.7;
        Float8_E4M3 b(a);
        EXPECT_EQ(std::bit_cast<uint8_t>(b.value), 0x3e) << "Conversion Error, copy construct";

        float a2 = 4.2;
        Float8_E4M3 b2 = a2;
        EXPECT_EQ(std::bit_cast<uint8_t>(b2.value), 0x48) << "Conversion Error, assignment";

        float a3 = 0.012;
        Float8_E4M3 b3(a3);
        EXPECT_EQ(std::bit_cast<uint8_t>(b3.value), 0x06) << "Conversion Error, Denormalised";

        float a4 = 732;
        Float8_E4M3 b4(a4);
        EXPECT_TRUE(b4.isnan()) << "Conversion Error, Should be NaN" << (int)std::bit_cast<uint8_t>(b4.value);

        float a5 = -448;
        Float8_E4M3 b5(a5);
        EXPECT_EQ(std::bit_cast<uint8_t>(b5.value), 0xFE) << "Largest Normal negative number";
    }

    {
        constexpr uint8_t signBit = 0b1000'0000;
        float a = -1.7;
        Float8_E4M3 b(a);
        EXPECT_EQ(std::bit_cast<uint8_t>(b.value), 0x3e + signBit) << "Conversion Error, copy construct";

        float a2 = -4.2;
        Float8_E4M3 b2 = a2;
        EXPECT_EQ(std::bit_cast<uint8_t>(b2.value), 0x48 + signBit) << "Conversion Error, assignment";

        float a3 = -0.012;
        Float8_E4M3 b3(a3);
        EXPECT_EQ(std::bit_cast<uint8_t>(b3.value), 0x06 + signBit) << "Conversion Error, Denormalised";

        float a4 = -732;
        Float8_E4M3 b4(a4);
        EXPECT_TRUE(b4.isnan()) << "Conversion Error, Should be NaN" << (int)std::bit_cast<uint8_t>(b4.value);
        EXPECT_EQ(b4.value, 0x7F + signBit);
    }
}

TEST(Scalar, FP8toFP32)
{
    {
        float a = 1.7;
        Float8_E4M3 b(a);
        a = (float)b;
        EXPECT_FLOAT_EQ(a, 1.75) << "Error in cast. Prerequisite: FP32toFP8";

        float a2 = 4.2;
        Float8_E4M3 b2 = a2;
        a2 = (float)b2;
        EXPECT_FLOAT_EQ(a2, 4.) << "Error in cast. Prerequisite: FP32toFP8";

        float a3 = 0.012;
        Float8_E4M3 b3(a3);
        a3 = (float)b3;
        EXPECT_FLOAT_EQ(a3, 0.01171875) << "Conversion Error, Denormalised. Prerequisite: FP32toFP8";

#ifndef __FAST_MATH__ // nan not guaranteed to work in fast math
        float a4 = 732;
        Float8_E4M3 b4(a4);
        a4 = (float)b4;
        EXPECT_TRUE(std::isnan(a4)) << "Conversion Error, NaN. Prerequisite: FP32toFP8";
#endif //__FAST_MATH_

        float a5 = 0.00006;
        Float8_E4M3 b5(a5);
        a5 = b5;
        EXPECT_FLOAT_EQ(a5, 0.) << "Conversion Error, too small. Prerequisite: FP32toFP8";
    }

    {
        float a = -1.7;
        Float8_E4M3 b(a);
        a = (float)b;
        EXPECT_FLOAT_EQ(a, -1.75) << "Error in cast. Prerequisite: FP32toFP8";

        float a2 = -4.2;
        Float8_E4M3 b2 = a2;
        a2 = (float)b2;
        EXPECT_FLOAT_EQ(a2, -4.) << "Error in cast. Prerequisite: FP32toFP8";

        float a3 = -0.012;
        Float8_E4M3 b3(a3);
        a3 = (float)b3;
        EXPECT_FLOAT_EQ(a3, -0.01171875) << "Conversion Error, Denormalised. Prerequisite: FP32toFP8";

#ifndef __FAST_MATH__ // nan not guaranteed to work in fast math
        float a4 = -732;
        Float8_E4M3 b4(a4);
        a4 = (float)b4;
        EXPECT_TRUE(std::isnan(a4))
            << "Conversion Error, NaN. Prerequisite: FP32toFP8. value of a4: " << a4 << " bytes: " << std::bit_cast<uint32_t>(a4);
#endif //__FAST_MATH_

        float a5 = -0.00006;
        Float8_E4M3 b5(a5);
        a5 = b5;
        EXPECT_FLOAT_EQ(a5, 0.) << "Conversion Error, NaN. Prerequisite: FP32toFP8";
    }
}

TEST(Scalar, FP8Calculations)
{
    float a = 1.7;
    Float8_E4M3 b(a);
    a = 0.01;
    b += a;
    a = (float)b;
    EXPECT_FLOAT_EQ(a, 1.75) << "fp8+=fp32 adding tiny thing, Prerequisite: casting";

    float a2 = 1.7;
    Float8_E4M3 b2(a2);
    a2 = 0.12;
    b2 += a2;
    a2 = (float)b2;
    EXPECT_FLOAT_EQ(a2, 1.875) << "fp8+=fp32 adding large enough thing, Prerequisite: casting";

    float a3 = 0.1;
    Float8_E4M3 b3(a3);
    a3 = 1.7;
    a3 += b3;
    EXPECT_FLOAT_EQ(a3, 1.8015625) << "fp32+=fp8 adding, Prerequisite: casting";

    float a4 = 1.7;
    Float8_E4M3 b4(a4);
    Float8_E4M3 c4;
    c4 = b4 + b4;
    a4 = (float)c4;
    EXPECT_FLOAT_EQ(a4, 3.5) << "fp32+=fp8 adding large enough thing, Prerequisite: casting";
}

TEST(Scalar, CastFP32FP8FP32AllCases)
{
    for (int bits = 0; bits <= 0xff; bits++)
    {
        Float8_E4M3 a;
        a.value = bits;

        float decoded = a.fp8_to_fp32();
        Float8_E4M3 aPrime(decoded);

        if (std::isnan(decoded))
        {
            EXPECT_TRUE(aPrime.isnan());
        }
        else
        {
            EXPECT_EQ(a.value, aPrime.value);
        }
    }
}

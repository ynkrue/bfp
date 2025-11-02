#include <gtest/gtest.h>

#include "bfp/hello.h"
#include "bfp/cu/hello.h"

#include "Scalar/Float8_E4M3.h"
#include "Tensor/BasicVector.h"
#include "Tensor/BasicMatrix.h"
#include "Tensor/BlockVector.h"
#include "Tensor/BlockMatrix.h"

TEST(Hello, Hello)
{
    bfp::hello();
}

TEST(Scalar, FP32toFP8)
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

TEST(Scalar, FP8toFP32)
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

    float a4 = 732;
    Float8_E4M3 b4(a4);
    a4 = (float)b4;
    EXPECT_TRUE(std::isnan(a4)) << "Conversion Error, NaN. Prerequisite: FP32toFP8";

    float a5 = 0.00006;
    Float8_E4M3 b5(a5);
    a5 = b5;
    EXPECT_FLOAT_EQ(a5, 0.) << "Conversion Error, NaN. Prerequisite: FP32toFP8";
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


TEST(Tensor, Vector)
{
  Tensor::Vector<3, double> a;
    a.setZero();
    EXPECT_DOUBLE_EQ(a[0], 0.) << "Error setZero";
    EXPECT_DOUBLE_EQ(a[1], 0.) << "Error setZero";
    EXPECT_DOUBLE_EQ(a[2], 0.) << "Error setZero";
    EXPECT_EQ(a.size(), 3) << "Error Wrong Size";

    Tensor::Vector<3, float> a2 = {1.2f, 1.6f, -0.5f};
    EXPECT_FLOAT_EQ(a2[0], 1.2f) << "Error initaliser list";
    EXPECT_FLOAT_EQ(a2[1], 1.6f) << "Error initaliser list";
    EXPECT_FLOAT_EQ(a2[2], -0.5f) << "Error initaliser list";
    EXPECT_EQ(a2.size(), 3) << "Error Wrong Size";

    int b3[3]; b3[0] = 1; b3[1]=-3; b3[2]=2;

    Tensor::Vector<3,int> a3(b3);
    EXPECT_EQ(a3[0], 1) << "Error existing memory";
    EXPECT_EQ(a3[1], -3) << "Error existing memory";
    EXPECT_EQ(a3[2], 2) << "Error existing memory";
    EXPECT_EQ(a3.size(), 3) << "Error Wrong Size";

    Tensor::Vector<3,int> a4 = a3;
    EXPECT_EQ(a4[0], 1) << "Error initaliser list";
    EXPECT_EQ(a4[1], -3) << "Error initaliser list";
    EXPECT_EQ(a4[2], 2) << "Error initaliser list";
    EXPECT_EQ(a4.size(), 3) << "Error Wrong Size";
    EXPECT_EQ(a3.data(), a4.data()) << "Reference Copy failed";

    // TODO what should happen here? b4 is not the owner of the memory
    // Tensor::Vector<3,int> a5 = std::move(b4);

    Tensor::Vector<3,float> a5 = std::move(a2);
    EXPECT_EQ(a5[0], 1.2f) << "Error move";
    EXPECT_EQ(a5[1], 1.6f) << "Error move";
    EXPECT_EQ(a5[2], -0.5f) << "Error move";
    EXPECT_EQ(a5.size(), 3) << "Error Wrong Size";
}

TEST(Tensor, VectorFloat32Dot)
{
    // Float vectors (dot product works)
    Tensor::Vector<3, float> v1 = {1.0f, 2.0f, 3.0f};
    Tensor::Vector<3, float> v2 = {4.0f, 5.0f, 6.0f};

    float result = v1.dot(v2);

    // Dot product: 1*4 + 2*5 + 3*6 = 32
    EXPECT_FLOAT_EQ(result, 32.0f) << "Dot product calculation error";

    // Another test with negative and zero values
    Tensor::Vector<3, float> v3 = {0.0f, -1.0f, 2.0f};
    Tensor::Vector<3, float> v4 = {3.0f, 1.0f, -2.0f};

    float result2 = v3.dot(v4);
    // 0*3 + (-1)*1 + 2*(-2) = -1 - 4 = -5
    EXPECT_FLOAT_EQ(result2, -5.0f) << "Dot product calculation error with negative values";

    // Optional: test owning + non-owning combination
    float raw[3] = {2.0f, -1.0f, 3.0f};
    Tensor::Vector<3, float> v5(raw);
    Tensor::Vector<3, float> v6 = {1.0f, 2.0f, 3.0f};

    float result3 = v5.dot(v6);
    // 2*1 + (-1)*2 + 3*3 = 2 -2 +9 = 9
    EXPECT_FLOAT_EQ(result3, 9.0f) << "Dot product error with non-owning vector";
}

TEST(Tensor, Matrix)
{
  Tensor::Matrix<3,1, double> a;
    a.setZero();
    EXPECT_DOUBLE_EQ(a[0][0], 0.) << "Error setZero";
    EXPECT_DOUBLE_EQ(a[1][0], 0.) << "Error setZero";
    EXPECT_DOUBLE_EQ(a[2][0], 0.) << "Error setZero";
    EXPECT_EQ(a.size(), 3) << "Error Wrong Size";
    EXPECT_EQ(a.rows(), 3) << "Error Wrong Size";
    EXPECT_EQ(a.cols(), 1) << "Error Wrong Size";

    Tensor::Matrix<2,2, float> a2 = {{1.2f, 1.6f},{ -0.5f, 1.f}};
    EXPECT_FLOAT_EQ(a2[0][0], 1.2f) << "Error initaliser list";
    EXPECT_FLOAT_EQ(a2[0][1], 1.6f) << "Error initaliser list";
    EXPECT_FLOAT_EQ(a2[1][0], -0.5f) << "Error initaliser list";
    EXPECT_FLOAT_EQ(a2[1][1], 1.f) << "Error initaliser list";
    EXPECT_FLOAT_EQ(a2[1][0], a2(1,0)) << "Error not same [] and ()";
    EXPECT_FLOAT_EQ(a2[1][1], a2(1,1)) << "Error  not same [] and ()"; 
    EXPECT_EQ(a2.size(), 4) << "Error Wrong Size";

    float raw[6] = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};

    // Non-owning: pass pointer to Matrix
    Tensor::Matrix<2,3,float> mat(raw);
    // Check access via []
    EXPECT_FLOAT_EQ(mat[0][0], 1.f);
    EXPECT_FLOAT_EQ(mat[1][0], 2.f);
    EXPECT_FLOAT_EQ(mat[0][1], 3.f);
    EXPECT_FLOAT_EQ(mat[1][2], 6.f);
    // Check size and shape
    EXPECT_EQ(mat.size(), 6);
    EXPECT_EQ(mat.rows(), 2);
    EXPECT_EQ(mat.cols(), 3);
    // Modify via matrix updates original array
    mat[1][0] = 99.f;
    EXPECT_FLOAT_EQ(raw[1], 99.f); // column-major: col=0,row=1 -> index 1
}

TEST(Tensor, BlockVector)
{
  Tensor::BlockVector<4,2,Float8_E4M3,double, double>
       a({1.25f,0.f,1.f,2.f},
	 {2.f,3.f},
	 {7.f,1.3f});
    EXPECT_FLOAT_EQ(a(0), 9.5) << "Error initalizer list";
    EXPECT_FLOAT_EQ(a(1), 7.) << "Error initalizer list";
    EXPECT_FLOAT_EQ(a(2), 4.3) << "Error initalizer list";
    EXPECT_FLOAT_EQ(a(3), 7.3) << "Error initalizer list";
    EXPECT_EQ(a.size(), 4) << "Error Wrong Size";
}

TEST(Tensor, BlockMatrix)
{
  Tensor::BlockMatrix<2,2,1,Float8_E4M3,double, double>
       a({1.25f,0.f,1.f,2.f},
	 {2.f,3.f,0.f,0.f},
	 {7.f,1.3f,0.f,0.f});
  EXPECT_FLOAT_EQ(a(0,0), 9.5) << "Error initalizer list";
  EXPECT_FLOAT_EQ(a(1,0), 1.3) << "Error initalizer list";
  EXPECT_FLOAT_EQ(a(0,1), 0.) << "Error initalizer list";
  EXPECT_FLOAT_EQ(a(1,1), 0.) << "Error initalizer list";
    EXPECT_EQ(a.size(), 4) << "Error Wrong Size";
}


#if BFP_CUDA_ENABLED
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
#endif // BFP_CUDA_ENABLED

int main(int argc, char** argv)
{
    testing::InitGoogleTest(&argc, argv);

    return RUN_ALL_TESTS();
}

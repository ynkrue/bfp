#include "bfp/Memory.h"
#include "bfp/scalar/PackedE4M3.h"
#include "bfp/storage/TensorData.h"
#include "bfp/Tensor.h"

#include <algorithm>
#include <numeric>
#include <vector>

using Float8_E4M3 = bfp::Float8_E4M3;

TEST(Tensor, Vector)
{
    // ----- Basic setZero -----
    bfp::Vector<double> a(3);
    a.setZero();
    EXPECT_DOUBLE_EQ(a[0], 0.) << "Error: setZero failed at index 0";
    EXPECT_DOUBLE_EQ(a[1], 0.) << "Error: setZero failed at index 1";
    EXPECT_DOUBLE_EQ(a[2], 0.) << "Error: setZero failed at index 2";
    EXPECT_EQ(a.size(), 3) << "Error: Wrong size after setZero";

    // ----- Initializer list -----
    bfp::Vector<float> a2({1.2f, 1.6f, -0.5f});
    EXPECT_FLOAT_EQ(a2[0], 1.2f) << "Error: initializer list value mismatch at index 0";
    EXPECT_FLOAT_EQ(a2[1], 1.6f) << "Error: initializer list value mismatch at index 1";
    EXPECT_FLOAT_EQ(a2[2], -0.5f) << "Error: initializer list value mismatch at index 2";
    EXPECT_EQ(a2.size(), 3) << "Error: Wrong size after initializer list";

    // ----- Existing memory (non-owning) -----
    int b3[3] = {1, -3, 2};
    bfp::Vector<int> a3(b3);
    EXPECT_EQ(a3[0], 1) << "Error: non-owning memory value mismatch at index 0";
    EXPECT_EQ(a3[1], -3) << "Error: non-owning memory value mismatch at index 1";
    EXPECT_EQ(a3[2], 2) << "Error: non-owning memory value mismatch at index 2";
    EXPECT_EQ(a3.size(), 3) << "Error: Wrong size for owning vector";

    // ----- Copy (alias, non-owning) -----
    bfp::Vector<int> a4 = a3;
    EXPECT_EQ(a4[0], 1) << "Error: copy constructor failed at index 0";
    EXPECT_EQ(a4[1], -3) << "Error: copy constructor failed at index 1";
    EXPECT_EQ(a4[2], 2) << "Error: copy constructor failed at index 2";
    EXPECT_EQ(a4.size(), 3) << "Error: Wrong size after copy constructor";
    EXPECT_EQ(a3.data(), a4.data()) << "Error: Copy is not an alias (expected non-owning reference)";

    // ----- Move constructor -----
    bfp::Vector<float> a5 = std::move(a2);
    EXPECT_FLOAT_EQ(a5[0], 1.2f) << "Error: move constructor failed at index 0";
    EXPECT_FLOAT_EQ(a5[1], 1.6f) << "Error: move constructor failed at index 1";
    EXPECT_FLOAT_EQ(a5[2], -0.5f) << "Error: move constructor failed at index 2";
    EXPECT_EQ(a5.size(), 3) << "Error: Wrong size after move constructor";
    EXPECT_EQ(a2.size(), 0) << "Error: moved-from vector should have size 0";

    // ----- setValue -----
    a5.setValue(3.14f);
    EXPECT_FLOAT_EQ(a5[0], 3.14f) << "Error: setValue failed at index 0";
    EXPECT_FLOAT_EQ(a5[1], 3.14f) << "Error: setValue failed at index 1";
    EXPECT_FLOAT_EQ(a5[2], 3.14f) << "Error: setValue failed at index 2";

    // ----- Assignment via raw array -----
    int arr[3] = {7, 8, 9};
    bfp::Vector<int> a6(3);
    a6 = arr;
    EXPECT_EQ(a6[0], 7) << "Error: assignment from array failed at index 0";
    EXPECT_EQ(a6[1], 8) << "Error: assignment from array failed at index 1";
    EXPECT_EQ(a6[2], 9) << "Error: assignment from array failed at index 2";

    // ----- Self-assignment -----
    a6 = a6;
    EXPECT_EQ(a6[0], 7) << "Error: self-assignment corrupted index 0";
    EXPECT_EQ(a6[1], 8) << "Error: self-assignment corrupted index 1";
    EXPECT_EQ(a6[2], 9) << "Error: self-assignment corrupted index 2";
}

TEST(Tensor, Vector2)
{
    // ----- Default constructor -----
    bfp::Vector<double> dflt;
    EXPECT_EQ(dflt.size(), 0) << "Error: Default constructor should produce empty vector";

    // ----- setSize -----
    bfp::Vector<float> v(2);
    v.setSize(5);
    EXPECT_EQ(v.size(), 5) << "Error: setSize did not resize correctly";
    v.setValue(1.f);
    for (std::size_t i = 0; i < v.size(); ++i)
        EXPECT_FLOAT_EQ(v[i], 1.f) << "Error: setValue after setSize failed at index " << i;

    // ----- Non-owning assignment -----
    float arr[3] = {3.f, 4.f, 5.f};
    bfp::Vector<float> copy(arr);
    bfp::Vector<float> alias = copy; // alias copy
    alias[1] = 99.f;
    EXPECT_FLOAT_EQ(copy[1], 99.f) << "Error: non-owning copy assignment did not update external memory";

    // ----- Move assignment -----

    bfp::Vector<float> a({1.f, 2.f, 3.f});
    bfp::Vector<float> b;
    b = std::move(a);
    EXPECT_EQ(b.size(), 3) << "Error: Move assignment size incorrect";
    EXPECT_FLOAT_EQ(b[0], 1.f) << "Error: Move assignment value mismatch at index 0";
    EXPECT_FLOAT_EQ(b[1], 2.f) << "Error: Move assignment value mismatch at index 1";
    EXPECT_FLOAT_EQ(b[2], 3.f) << "Error: Move assignment value mismatch at index 2";
    EXPECT_EQ(a.size(), 0) << "Error: Moved-from vector should be empty";

    // ----- Assignment from initializer list -----
    bfp::Vector<int> v2(3);
    v2 = {7, 8, 9};
    EXPECT_EQ(v2.size(), 3) << "Error: assignment from initializer list size incorrect";
    EXPECT_EQ(v2[0], 7) << "Error: assignment from initializer list value mismatch index 0";
    EXPECT_EQ(v2[1], 8) << "Error: assignment from initializer list value mismatch index 1";
    EXPECT_EQ(v2[2], 9) << "Error: assignment from initializer list value mismatch index 2";

    // ----- Assignment from raw array -----
    int arr2[4] = {1, 2, 3, 4};
    v2.setSize(4);
    v2 = arr2;
    for (int i = 0; i < 4; ++i)
        EXPECT_EQ(v2[i], arr2[i]) << "Error: assignment from raw array mismatch at index " << i;

    // ----- Self-assignment -----
    v2 = v2;
    for (int i = 0; i < 4; ++i)
        EXPECT_EQ(v2[i], arr2[i]) << "Error: self-assignment corrupted value at index " << i;

    // ----- Check setZero after setSize -----
    v2.setZero();
    for (int i = 0; i < 4; ++i)
        EXPECT_EQ(v2[i], 0) << "Error: setZero after setSize failed at index " << i;
}

TEST(Tensor, VectorFloat32Dot)
{
    // Float vectors (dot product works)
    bfp::Vector<float> v1 = {1.0f, 2.0f, 3.0f};
    bfp::Vector<float> v2 = {4.0f, 5.0f, 6.0f};

    float result = v1.dot(v2);

    // Dot product: 1*4 + 2*5 + 3*6 = 32
    EXPECT_FLOAT_EQ(result, 32.0f) << "Dot product calculation error";

    // Another test with negative and zero values
    bfp::Vector<float> v3 = {0.0f, -1.0f, 2.0f};
    bfp::Vector<float> v4 = {3.0f, 1.0f, -2.0f};

    float result2 = v3.dot(v4);
    // 0*3 + (-1)*1 + 2*(-2) = -1 - 4 = -5
    EXPECT_FLOAT_EQ(result2, -5.0f) << "Dot product calculation error with negative values";

    // Optional: test owning + non-owning combination
    float raw[3] = {2.0f, -1.0f, 3.0f};
    bfp::Vector<float> v5(raw);
    bfp::Vector<float> v6 = {1.0f, 2.0f, 3.0f};

    float result3 = v5.dot(v6);
    // 2*1 + (-1)*2 + 3*3 = 2 -2 +9 = 9
    EXPECT_FLOAT_EQ(result3, 9.0f) << "Dot product error with non-owning vector";
}

TEST(Tensor, VectorOperators)
{
    bfp::Vector<float> v1 = {1.f, 2.f, 3.f};
    bfp::Vector<float> v2 = {4.f, 5.f, 6.f};

    // ----- operator+ -----
    bfp::Vector<float> v_add = v1 + v2;
    EXPECT_FLOAT_EQ(v_add[0], 5.f);
    EXPECT_FLOAT_EQ(v_add[1], 7.f);
    EXPECT_FLOAT_EQ(v_add[2], 9.f);

    // ----- operator- -----
    bfp::Vector<float> v_sub = v2 - v1;
    EXPECT_FLOAT_EQ(v_sub[0], 3.f);
    EXPECT_FLOAT_EQ(v_sub[1], 3.f);
    EXPECT_FLOAT_EQ(v_sub[2], 3.f);

    // ----- operator+= -----
    bfp::Vector<float> v3 = v1;
    v3 += v2;
    EXPECT_FLOAT_EQ(v3[0], 5.f);
    EXPECT_FLOAT_EQ(v3[1], 7.f);
    EXPECT_FLOAT_EQ(v3[2], 9.f);

    // ----- operator-= -----
    bfp::Vector<float> v4 = v3;
    v4 -= v2;
    EXPECT_FLOAT_EQ(v4[0], 1.f);
    EXPECT_FLOAT_EQ(v4[1], 2.f);
    EXPECT_FLOAT_EQ(v4[2], 3.f);
}

TEST(Tensor, Matrix)
{
    bfp::Matrix<double> a(3, 1);
    a.setZero();
    EXPECT_DOUBLE_EQ(a[0][0], 0.) << "Error setZero";
    EXPECT_DOUBLE_EQ(a[1][0], 0.) << "Error setZero";
    EXPECT_DOUBLE_EQ(a[2][0], 0.) << "Error setZero";
    EXPECT_EQ(a.size(), 3) << "Error Wrong Size";
    EXPECT_EQ(a.rows(), 3) << "Error Wrong Size";
    EXPECT_EQ(a.cols(), 1) << "Error Wrong Size";

    bfp::Matrix<float> a2({{1.2f, 1.6f}, {-0.5f, 1.f}});
    EXPECT_FLOAT_EQ(a2[0][0], 1.2f) << "Error initaliser list";
    EXPECT_FLOAT_EQ(a2[0][1], 1.6f) << "Error initaliser list";
    EXPECT_FLOAT_EQ(a2[1][0], -0.5f) << "Error initaliser list";
    EXPECT_FLOAT_EQ(a2[1][1], 1.f) << "Error initaliser list";
    EXPECT_FLOAT_EQ(a2[1][0], a2(1, 0)) << "Error not same [] and ()";
    EXPECT_FLOAT_EQ(a2[1][1], a2(1, 1)) << "Error  not same [] and ()";
    EXPECT_EQ(a2.size(), 4) << "Error Wrong Size";

    float raw[6] = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};

    // Non-owning: pass pointer to Matrix
    bfp::Matrix<float> mat(2, 3, raw);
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

TEST(Tensor, Matrix2)
{
    // --- Test setValue ---
    bfp::Matrix<int> mat1(2, 3);
    mat1.setValue(7);
    for (std::size_t r = 0; r < mat1.rows(); ++r)
        for (std::size_t c = 0; c < mat1.cols(); ++c)
            EXPECT_EQ(mat1[r][c], 7) << "Error in setValue at [" << r << "][" << c << "]";

    // --- Test copy constructor (alias) ---
    bfp::Matrix<int> mat2 = mat1;
    EXPECT_EQ(mat2.rows(), 2) << "Copy constructor: wrong number of rows";
    EXPECT_EQ(mat2.cols(), 3) << "Copy constructor: wrong number of cols";
    mat2[0][0] = 42; // should affect mat1 as well (alias)
    EXPECT_EQ(mat1[0][0], 42) << "Copy constructor alias behavior failed";

    // --- Test copy assignment ---
    bfp::Matrix<int> mat3(2, 3);
    mat3 = mat1;
    EXPECT_EQ(mat3[0][0], 42) << "Copy assignment failed for [0][0]";
    mat3[1][2] = 99;
    EXPECT_EQ(mat1[1][2], 99) << "Copy assignment alias behavior failed for [1][2]";

    // --- Test move constructor ---
    bfp::Matrix<int> mat4(std::move(mat3));
    EXPECT_EQ(mat4[1][2], 99) << "Move constructor failed for [1][2]";
    EXPECT_EQ(mat3.size(), 0) << "Move constructor: moved-from matrix not empty";

    // --- Test move assignment ---
    bfp::Matrix<int> mat5(1, 1);
    mat5 = std::move(mat4);
    EXPECT_EQ(mat5[1][2], 99) << "Move assignment failed for [1][2]";
    EXPECT_EQ(mat4.size(), 0) << "Move assignment: moved-from matrix not empty";

    // --- Test flat initializer list assignment ---
    bfp::Matrix<float> mat6(2, 3);
    mat6 = {10.f, 20.f, 30.f, 40.f, 50.f, 60.f};
    EXPECT_EQ(mat6.rows(), 2) << "Flat initializer list: wrong number of rows";
    EXPECT_EQ(mat6.cols(), 3) << "Flat initializer list: wrong number of cols";
    EXPECT_FLOAT_EQ(mat6[0][0], 10.f) << "Flat initializer list: wrong value at [0][0]";
    EXPECT_FLOAT_EQ(mat6[1][2], 60.f) << "Flat initializer list: wrong value at [1][2]";

    // --- Test nested initializer list assignment ---
    bfp::Matrix<float> mat7(2, 3);
    mat7 = {{1.f, 2.f, 3.f}, {4.f, 5.f, 6.f}}; // row-major input
    EXPECT_FLOAT_EQ(mat7[0][0], 1.f) << "Nested initializer list: wrong value at [0][0]";
    EXPECT_FLOAT_EQ(mat7[0][1], 2.f) << "Nested initializer list: wrong value at [0][1]";
    EXPECT_FLOAT_EQ(mat7[1][2], 6.f) << "Nested initializer list: wrong value at [1][2]";

    // --- Test edge case: 0x0 matrix ---
    bfp::Matrix<int> empty;
    EXPECT_EQ(empty.rows(), 0) << "0x0 matrix: wrong number of rows";
    EXPECT_EQ(empty.cols(), 0) << "0x0 matrix: wrong number of cols";
    EXPECT_EQ(empty.size(), 0) << "0x0 matrix: wrong size";

    // --- Test setSize ---
    empty.setSize(2, 2);
    EXPECT_EQ(empty.rows(), 2) << "setSize: wrong number of rows";
    EXPECT_EQ(empty.cols(), 2) << "setSize: wrong number of cols";
    empty.setZero();
    for (std::size_t r = 0; r < 2; ++r)
        for (std::size_t c = 0; c < 2; ++c)
            EXPECT_EQ(empty[r][c], 0) << "setZero failed at [" << r << "][" << c << "]";

    // --- Test assignment from array ---
    int arr[6] = {1, 2, 3, 4, 5, 6};
    bfp::Matrix<int> mat8(2, 3);
    mat8 = arr;
    EXPECT_EQ(mat8[0][0], 1) << "Array assignment: wrong value at [0][0]";
    EXPECT_EQ(mat8[1][2], 6) << "Array assignment: wrong value at [1][2]";

    // --- Test non-owning memory assignment and update ---
    float raw[4] = {1.f, 2.f, 3.f, 4.f};
    bfp::Matrix<float> mat9(2, 2, raw);
    mat9[1][1] = 99.f;
    EXPECT_FLOAT_EQ(raw[3], 99.f) << "Non-owning memory update failed at raw[3]";

#ifdef DEBUG
    // --- Optional: test bounds checking (debug/assert) ---
    EXPECT_DEATH(mat9[2][0], ".*") << "Out-of-bounds row access did not crash";
    EXPECT_DEATH(mat9[0][2], ".*") << "Out-of-bounds column access did not crash";
#endif
}

TEST(Tensor, MatrixOperators)
{
    bfp::Matrix<float> A = {{1.f, 2.f}, {3.f, 4.f}}; // 2x2
    bfp::Matrix<float> B = {{5.f, 6.f}, {7.f, 8.f}}; // 2x2

    // ----- operator+ -----
    bfp::Matrix<float> C_add = A + B;
    EXPECT_FLOAT_EQ(C_add[0][0], 6.f);
    EXPECT_FLOAT_EQ(C_add[0][1], 8.f);
    EXPECT_FLOAT_EQ(C_add[1][0], 10.f);
    EXPECT_FLOAT_EQ(C_add[1][1], 12.f);

    // ----- operator- -----
    bfp::Matrix<float> C_sub = B - A;
    EXPECT_FLOAT_EQ(C_sub[0][0], 4.f);
    EXPECT_FLOAT_EQ(C_sub[0][1], 4.f);
    EXPECT_FLOAT_EQ(C_sub[1][0], 4.f);
    EXPECT_FLOAT_EQ(C_sub[1][1], 4.f);

    // ----- operator+= -----
    bfp::Matrix<float> D = A;
    D += B;
    EXPECT_FLOAT_EQ(D[0][0], 6.f);
    EXPECT_FLOAT_EQ(D[0][1], 8.f);
    EXPECT_FLOAT_EQ(D[1][0], 10.f);
    EXPECT_FLOAT_EQ(D[1][1], 12.f);

    // ----- operator-= -----
    bfp::Matrix<float> E = D;
    E -= B;
    EXPECT_FLOAT_EQ(E[0][0], 1.f);
    EXPECT_FLOAT_EQ(E[0][1], 2.f);
    EXPECT_FLOAT_EQ(E[1][0], 3.f);
    EXPECT_FLOAT_EQ(E[1][1], 4.f);
}

TEST(Tensor, MatrixVectorMultiplication)
{
    bfp::Matrix<float> A = {{1.f, 2.f}, {3.f, 4.f}}; // 2x2
    bfp::Vector<float> x = {5.f, 6.f};               // size 2

    bfp::Vector<float> y = A * x; // matrix-vector multiply
    // y[0] = 1*5 + 2*6 = 17
    // y[1] = 3*5 + 4*6 = 39
    EXPECT_FLOAT_EQ(y[0], 17.f);
    EXPECT_FLOAT_EQ(y[1], 39.f);
}

TEST(Tensor, MatrixMatrixMultiplication)
{
    bfp::Matrix<float> A = {{1.f, 2.f, 3.f}, {4.f, 5.f, 6.f}};      // 2x3
    bfp::Matrix<float> B = {{7.f, 8.f}, {9.f, 10.f}, {11.f, 12.f}}; // 3x2

    bfp::Matrix<float> C = A * B; // 2x2 result

    // C[0][0] = 1*7 + 2*9 + 3*11 = 58
    // C[0][1] = 1*8 + 2*10 + 3*12 = 64
    // C[1][0] = 4*7 + 5*9 + 6*11 = 139
    // C[1][1] = 4*8 + 5*10 + 6*12 = 154
    EXPECT_FLOAT_EQ(C[0][0], 58.f);
    EXPECT_FLOAT_EQ(C[0][1], 64.f);
    EXPECT_FLOAT_EQ(C[1][0], 139.f);
    EXPECT_FLOAT_EQ(C[1][1], 154.f);

    // ----- operator*= -----
    bfp::Matrix<float> D = A;
    D *= B;
    EXPECT_FLOAT_EQ(D[0][0], 58.f);
    EXPECT_FLOAT_EQ(D[0][1], 64.f);
    EXPECT_FLOAT_EQ(D[1][0], 139.f);
    EXPECT_FLOAT_EQ(D[1][1], 154.f);
}

TEST(Tensor, BlockVector)
{
    // --- Test initializer list constructor ---
    bfp::BlockVector<2, Float8_E4M3, double, double>
        a({1.25f, 0.f, 1.f, 2.f},
          {2.f, 3.f},
          {7.f, 1.3f});
    EXPECT_FLOAT_EQ(a(0), 9.5) << "Error initalizer list";
    EXPECT_FLOAT_EQ(a(1), 7.) << "Error initalizer list";
    EXPECT_FLOAT_EQ(a(2), 4.3) << "Error initalizer list";
    EXPECT_FLOAT_EQ(a(3), 7.3) << "Error initalizer list";
    EXPECT_EQ(a.size(), 4) << "Error Wrong Size";

    // --- Test default constructor + setSize ---
    bfp::BlockVector<2, Float8_E4M3, double, double> b;
    b.setSize(4);
    EXPECT_EQ(b.size(), 4) << "setSize failed";

    // --- Test copy constructor (alias) ---
    bfp::BlockVector<2, Float8_E4M3, double, double> c = a;
    EXPECT_EQ(c.size(), 4) << "Copy constructor: wrong size";
    EXPECT_FLOAT_EQ(c(0), 9.5);
    c.biases()[0] = Float8_E4M3(0.f); // modify underlying element
    EXPECT_FLOAT_EQ(a(0), 2.5f) << "Copy constructor alias behavior failed";

    // --- Test copy assignment (alias) ---
    bfp::BlockVector<2, Float8_E4M3, double, double> d(4);
    d = a;
    EXPECT_EQ(d.size(), 4);
    d.elements()[1] = Float8_E4M3(1.f);
    EXPECT_FLOAT_EQ(d(1), 2.f);
    EXPECT_FLOAT_EQ(a(1), 2.f) << "Copy assignment alias behavior failed";

    // --- Test move constructor ---
    bfp::BlockVector<2, Float8_E4M3, double, double> e(std::move(d));
    EXPECT_EQ(e.size(), 4);
    EXPECT_FLOAT_EQ(e(1), 2.f);
    EXPECT_EQ(d.size(), 0) << "Move constructor: moved-from vector not empty";

    // --- Test move assignment ---
    bfp::BlockVector<2, Float8_E4M3, double, double> f(1);
    f = std::move(e);
    EXPECT_EQ(f.size(), 4);
    EXPECT_FLOAT_EQ(f(1), 2.f);
    EXPECT_EQ(e.size(), 0) << "Move assignment: moved-from vector not empty";
}

TEST(Tensor, BlockVec_Dot_Block128_Manual)
{
    using namespace bfp;
    using E = Float8_E4M3;
    constexpr int BlockSize = 128;

    const int N = 256; // total Elements (multiple of BlockSize)
    const int blocks_per_dim = N / BlockSize;

    // --- Allocate BlockMatrix and BlockVector ---
    BlockVector<BlockSize, E, float, float> x(N);
    BlockVector<BlockSize, E, float, float> y(N);

    // --- Initialize vector x to 2 ---
    for (int b = 0; b < blocks_per_dim; ++b)
    {
        int block_start = b * BlockSize;
        for (int i = 0; i < BlockSize; ++i)
        {
            x.elements()[b * BlockSize + i] = 1.f;
        }
        x.scales()[b] = 1.f;
        x.biases()[b] = 1.f;
    }

    // --- Initialize vector x to 4 ---
    for (int b = 0; b < blocks_per_dim; ++b)
    {
        int block_start = b * BlockSize;
        for (int i = 0; i < BlockSize; ++i)
        {
            y.elements()[b * BlockSize + i] = 2.f;
        }
        y.scales()[b] = 2.f;
        y.biases()[b] = 0.f;
    }

    // --- Perform matrix-vector product ---
    float result = x.dot(y, false);
    // --- Verify results ---

    EXPECT_NEAR(result, N * 2 * 4, 0.1f)
        << "Failed Block Dot product";
}

TEST(Tensor, BlockMatrix)
{
    // --- Test initializer-list constructor ---
    bfp::BlockMatrix<2, float, double, double> a(2, 2,
                                                 {1.f, 2.f, 3.f, 4.f}, // elements
                                                 {0.5},                // scales (1 blocks)
                                                 {1.0}                 // biases (1 blocks)
    );

    EXPECT_FLOAT_EQ(a(0, 0), 1.f * 0.5 + 1.0) << "Error in block computation";
    EXPECT_FLOAT_EQ(a(0, 1), 2.f * 0.5 + 1.0) << "Error in block computation";
    EXPECT_FLOAT_EQ(a(1, 0), 3.f * 0.5 + 1.0) << "Error in block computation";
    EXPECT_FLOAT_EQ(a(1, 1), 4.f * 0.5 + 1.0) << "Error in block computation";

    EXPECT_EQ(a.size(), 4) << "Error Wrong Size";
    EXPECT_EQ(a.rows(), 2) << "Error Wrong rows";
    EXPECT_EQ(a.cols(), 2) << "Error Wrong cols";
    EXPECT_EQ(a.blockCount(), 1) << "Error Wrong block count";

    // --- Test element access ---
    a.elements()[0] = 10.f;
    EXPECT_FLOAT_EQ(a.elements()[0], 10.f) << "Error in elements() access";

    // --- Test scales/biases access ---
    a.scales()[0] = 2.0;
    a.biases()[0] = 3.0;
    EXPECT_FLOAT_EQ(a(0, 1), 2.f * 2.0 + 3.0) << "Error in scales/biases update";

    // --- Test copy constructor (alias) ---
    auto b = a;
    EXPECT_EQ(b.rows(), 2);
    EXPECT_EQ(b.cols(), 2);
    b.elements()[0] = -1.f;
    EXPECT_FLOAT_EQ(a.elements()[0], -1.f) << "Copy constructor alias failed";

    // --- Test copy assignment ---
    bfp::BlockMatrix<2, float, double, double> c(2, 2);
    c = a;
    EXPECT_FLOAT_EQ(c.elements()[0], -1.f) << "Copy assignment failed";
    c.elements()[1] = -2.f;
    EXPECT_FLOAT_EQ(a.elements()[1], -2.f) << "Copy assignment alias failed";

    // --- Test move constructor ---
    bfp::BlockMatrix<2, float, double, double> d(std::move(c));
    EXPECT_EQ(d.size(), 4);
    EXPECT_EQ(c.size(), 0); // moved-from

    // --- Test move assignment ---
    bfp::BlockMatrix<2, float, double, double> e(2, 2);
    e = std::move(d);
    EXPECT_EQ(e.size(), 4);
    EXPECT_EQ(d.size(), 0); // moved-from

    // --- Test raw pointer aliasing ---
    float rawElements[4] = {1.f, 2.f, 3.f, 4.f};
    double rawScales[1] = {1.0};
    double rawBiases[1] = {0.5};

    bfp::BlockMatrix<2, float, double, double> f(2, 2, rawElements, rawScales, rawBiases);
    EXPECT_FLOAT_EQ(f(0, 0), 1.f * 1.0 + 0.5);
    f.elements()[1] = 99.f;
    EXPECT_FLOAT_EQ(rawElements[1], 99.f) << "Non-owning raw pointer update failed";

    // --- Test default constructor / empty matrix ---
    bfp::BlockMatrix<2, float, double, double> empty;
    EXPECT_EQ(empty.rows(), 0);
    EXPECT_EQ(empty.cols(), 0);
    EXPECT_EQ(empty.size(), 0);
    EXPECT_EQ(empty.blockCount(), 0);

#ifdef DEBUG
    // Optional: bounds check (assert) test
    EXPECT_DEATH(f(2, 0), ".*");
    EXPECT_DEATH(f(0, 2), ".*");
#endif
}

TEST(Tensor, BlockOperations)
{
    using namespace bfp;
    using E = Float8_E4M3;
    constexpr int BS = 2;

    // Simple BlockVectors (2 blocks = 4 elements)
    BlockVector<BS, E, float, float> a(
        {1.f, 2.f, 3.f, 4.f},
        {1.f, 2.f},
        {0.f, 1.f});
    BlockVector<BS, E, float, float> b(
        {0.5f, 1.f, 1.5f, 2.f},
        {1.f, 2.f},
        {0.f, 1.f});

    // ----- operator+ -----
    BlockVector<BS, E, float, float> c = a + b;
    EXPECT_FLOAT_EQ(c(0), a(0) + b(0));
    EXPECT_FLOAT_EQ(c(1), a(1) + b(1));
    EXPECT_FLOAT_EQ(c(2), a(2) + b(2));
    EXPECT_FLOAT_EQ(c(3), a(3) + b(3));

    // ----- operator- -----
    BlockVector<BS, E, float, float> d = a - b;
    EXPECT_FLOAT_EQ(d(0), a(0) - b(0));
    EXPECT_FLOAT_EQ(d(1), a(1) - b(1));
    EXPECT_FLOAT_EQ(d(2), a(2) - b(2));
    EXPECT_FLOAT_EQ(d(3), a(3) - b(3));

    // ----- operator+= -----
    BlockVector<BS, E, float, float> e(
        {1.f, 2.f, 3.f, 4.f},
        {1.f, 2.f},
        {0.f, 1.f}); // Same as a, but not alias
    e += b;
    EXPECT_FLOAT_EQ(e(0), a(0) + b(0));
    EXPECT_FLOAT_EQ(e(3), a(3) + b(3));

    // ----- operator-= -----
    BlockVector<BS, E, float, float> f(
        {1.f, 2.f, 3.f, 4.f},
        {1.f, 2.f},
        {0.f, 1.f}); // Same as a, but not alias
    f -= b;
    EXPECT_FLOAT_EQ(f(0), a(0) - b(0));
    EXPECT_FLOAT_EQ(f(3), a(3) - b(3));

    // ----- scalar * vector -----
    BlockVector<BS, E, float, float> g = 2.0f * a;
    EXPECT_NEAR(g(0), 2.0f * a(0), 2.f);
    EXPECT_NEAR(g(3), 2.0f * a(3), 2.f);

    // ----- matrix + matrix -----
    BlockMatrix<BS, E, float, float> A(2, 2,
                                       {1.f, 2.f, 3.f, 4.f},
                                       {1.f},
                                       {0.f});
    BlockMatrix<BS, E, float, float> B(2, 2,
                                       {5.f, 6.f, 7.f, 8.f},
                                       {1.f},
                                       {0.f});

    auto C = A + B;
    EXPECT_NEAR(C(0, 0), 6.f, 2.f);
    EXPECT_NEAR(C(1, 1), 12.f, 2.f);

    auto D = B - A;
    EXPECT_NEAR(D(0, 0), 4.f, 2.f);
    EXPECT_NEAR(D(1, 1), 4.f, 2.f);


    /* Matrix Matrix no longer supported */
    
    // // ----- matrix × matrix -----
    // BlockMatrix<BS, E, float, float> M1(2, 4,
    //                                     {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f},
    //                                     {1.f, 1.f},
    //                                     {0.f, 0.f});
    // BlockMatrix<BS, E, float, float> M2(4, 2,
    //                                     {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f},
    //                                     {1.f, 1.f},
    //                                     {0.f, 0.f});

    // auto M3 = M1 * M2;

    // // Expected result from float math
    // EXPECT_NEAR(M3(0, 0), 30.f, 2.f);
    // EXPECT_NEAR(M3(0, 1), 70.f, 2.f);

    // ----- matrix × vector -----
    BlockVector<BS, E, float, float> x(
        {5.f, 7.f},
        {1.f},
        {0.f});
    BlockMatrix<BS, E, float, float> H(2, 2,
                                       {1.f, 2.f, 3.f, 4.f},
                                       {1.f},
                                       {0.f});
    BlockVector<BS, E, float, float> y = H * x;
    // y[0] = 1*5 + 2*7 = 19
    // y[1] = 3*5 + 4*7 = 38
    EXPECT_NEAR(y(0), 19.f, 2.f);
    EXPECT_NEAR(y(1), 43.f, 2.f);
}

TEST(Tensor, BlockMatVec_LowerTriangular_Block128_Manual)
{
    using namespace bfp;
    using E = Float8_E4M3;
    constexpr int BlockSize = 128;

    const int N = 256; // total rows/cols (multiple of BlockSize)
    const int blocks_per_dim = N / BlockSize;

    // --- Allocate BlockMatrix and BlockVector ---
    BlockMatrix<BlockSize, E, float, float> mat(N, N);
    BlockVector<BlockSize, E, float, float> x(N);
    BlockVector<BlockSize, E, float, float> y(N);

    // --- Initialize vector x to ones ---
    for (int b = 0; b < blocks_per_dim; ++b)
    {
        int block_start = b * BlockSize;
        for (int i = 0; i < BlockSize; ++i)
        {
            x.elements()[b * BlockSize + i] = 1.f;
        }
        x.scales()[b] = 1.f;
        x.biases()[b] = 0.f;
    }

    // --- Initialize lower-triangular matrix with scales=1, biases=0 ---
    for (int i = 0; i < N * N / BlockSize / BlockSize; ++i)
    {
        mat.scales()[i] = 1.f;
        mat.biases()[i] = 0.f;
    }

    for (int r_block = 0; r_block < N / BlockSize; ++r_block)
    {
        for (int c_block = 0; c_block < N / BlockSize; ++c_block)
        {
            int block_index = r_block * N / BlockSize + c_block;
            int block_base = block_index * BlockSize * BlockSize;
            mat.scales()[block_index] = 1.f;
            mat.biases()[block_index] = 0.f;
            for (int r = 0; r < BlockSize; ++r)
            {
                for (int c = 0; c < BlockSize; ++c)
                {
                    float val = r_block > c_block || (r_block == c_block && r >= c) ? 1.f : 0.f;
                    mat.elements()[block_base + r * BlockSize + c] = val;
                }
            }
        }
    }

    // --- Perform matrix-vector product ---
    bfp::setKernelMode(bfp::KernelMode::MANUAL);

    y = mat * x;
    bfp::setKernelMode(bfp::KernelMode::BLAS);
    // --- Verify results ---
    for (int r = 0; r < N; ++r)
    {
        float expected = static_cast<float>(r + 1); // sum of first (r+1) ones
        EXPECT_NEAR(y(r), expected, 10.f)           // What a fault tolerance :)
            << "Failed at row " << r;
    }
}

// TEST(Tensor, BlockMatMat_LowerTriangular_Block128_Manual)
// {
//     using namespace bfp;
//     using E = Float8_E4M3;
//     constexpr int BlockSize = 128;

//     const int N = 256; // total rows/cols (multiple of BlockSize)
//     const int blocks_per_dim = N / BlockSize;

//     // --- Allocate BlockMatrices ---
//     BlockMatrix<BlockSize, E, float, float> A(N, N);
//     BlockMatrix<BlockSize, E, float, float> B(N, N);
//     BlockMatrix<BlockSize, E, float, float> C(N, N);

//     // --- Initialize lower-triangular matrix A and B ---
//     for (int i = 0; i < N * N / BlockSize/BlockSize; ++i)
//     {
//         A.scales()[i] = 1.f;
//         A.biases()[i] = 0.f;
//         B.scales()[i] = 1.f;
//         B.biases()[i] = 0.f;
//     }

//     for (int i = 0; i < N; ++i)
//     {
//         for (int j = 0; j < N; ++j)
//         {
//             float val = (i >= j) ? 1.f : 0.f; // lower-triangular
//             A.elements()[i + j * N] = val;
//             B.elements()[i + j * N] = val;
//         }
//     }

//     // --- Perform matrix-matrix product ---
//     bfp::setUseBlas(false);
//     C = A * B;
//     bfp::setUseBlas(true);

//     // --- Verify results ---
//     for (int r = 0; r < N; ++r)
//     {
//         for (int c = 0; c < N; ++c)
//         {
//             float expected = static_cast<float>(std::max(r + 1 - c, 0)); // sum of ones in row r up to column r
//             EXPECT_NEAR(C(r, c), expected, 10.f)
//                 << "Failed at C(" << r << "," << c << ")";
//         }
//     }
// }

// TEST(Tensor, BlockMatMat_LowerTriangular_Block128_ManualBias)
// {
//     using namespace bfp;
//     using E = Float8_E4M3;
//     constexpr int BlockSize = 128;

//     const int N = 256; // total rows/cols (multiple of BlockSize)
//     const int blocks_per_dim = N / BlockSize;

//     // --- Allocate BlockMatrices ---
//     BlockMatrix<BlockSize, E, float, float> A(N, N);
//     BlockMatrix<BlockSize, E, float, float> B(N, N);
//     BlockMatrix<BlockSize, E, float, float> C(N, N);

//     // --- Initialize lower-triangular matrix A and B---
//     // a = 2 * 1 - 1 = 1 or 2 * 0.5 - 1 = 0
//     // b = 0.25 * 2 + 0.5 = 1 or 0.25 * -2 + 0.5
//     for (int i = 0; i < N * N / BlockSize; ++i)
//     {
//         A.scales()[i] = 2.f;
//         A.biases()[i] = -1.f;
//         B.scales()[i] = 0.25f;
//         B.biases()[i] = 0.5f;
//     }

//     for (int i = 0; i < N; ++i)
//     {
//         for (int j = 0; j < N; ++j)
//         {
//             float valA = (i >= j) ? 1.f : 0.5f; // lower-triangular
//             float valB = (i >= j) ? 2.f : -2.f; // lower-triangular
//             A.elements()[i + j * N] = valA;
//             B.elements()[i + j * N] = valB;
//         }
//     }

//     // --- Perform matrix-matrix product ---
//     bfp::setUseBlas(false);
//     C = A * B;
//     bfp::setUseBlas(true);

//     // --- Verify results ---
//     for (int r = 0; r < N; ++r)
//     {
//         for (int c = 0; c < N; ++c)
//         {
//             float expected = static_cast<float>(std::max(r + 1 - c, 0)); // sum of ones in row r up to column r
//             EXPECT_NEAR(C(r, c), expected, 10.f)
//                 << "Failed at C(" << r << "," << c << ")";
//         }
//     }
// }

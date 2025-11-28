// #include "bfp/Types.h"

// #include "bfp/quantization/Quantizer.h"
// #include "bfp/tensor/BasicVector.h"
// #include "bfp/tensor/BlockVector.h"

// #include <iostream>

// namespace quant = bfp::quantization;
// using MaxAbsQuant = quant::Quantizer<quant::QuantPolicy::MaxAbs>;
// using L2Quant = quant::Quantizer<quant::QuantPolicy::L2Norm>;


// TEST(Quantization, test)
// {
//   constexpr int Length = 3 * 4;
//   constexpr int BlockSize = 3;
//   constexpr int n_blocks = Length / BlockSize;

//   float input[Length] = {
//     1.0f, 2.0f, 3.0f,
//     6.0f, 6.0f, 8.0f,
//     3.0f, 110.0f, 50.0f,
//     6.0f, 6234.0f, 2000.0f,
//   };

//   float scales[n_blocks] = { 0.0f };
//   bfp::Float8_E4M3 out[Length] = {};

//   MaxAbsQuant::quantize_f32_scale<BlockSize>(input, out, scales, Length);

//   // for (int b = 0; b < n_blocks; ++b) {
//   //   int start = b * BlockSize;
//   //   std::cout << "block " << b << ": scale=" << scales[b] << "\n";
//   //   for (int j = 0; j < BlockSize; ++j) {
//   //     int idx = start + j;
//   //     float q = static_cast<float>(out[idx]);
//   //     float recon = scales[b] * q;
//   //     std::cout << "  elem[" << idx << "] input=" << input[idx]
//   //               << " q=" << q << " recon=" << recon << "\n";
//   //   }
//   // }
// }


// TEST(Quantization, test2)
// {
//   constexpr int Length = 3 * 4;
//   constexpr int BlockSize = 3;
//   constexpr int n_blocks = Length / BlockSize;

//   bfp::Vector input {
//     1.0f, 2.0f, 3.0f,
//     6.0f, 6.0f, 8.0f,
//     3.0f, 110.0f, 50.0f,
//     6.0f, 6.0f, 6.0f,
//   };

//   bfp::BlockVector<BlockSize, bfp::Float8_E4M3, float, float> res(input);

//   // for (int b = 0; b < n_blocks; ++b) {
//   //   int start = b * BlockSize;
//   //   std::cout << "block " << b << ": scale=" << res.scales()[b] << ", bias=" << res.biases()[b] << "\n";
//   //   for (int j = 0; j < BlockSize; ++j) {
//   //     int idx = start + j;
//   //     float elem = static_cast<float>(res.elements()[idx]);
//   //     float recon = res.scales()[b] * elem + res.biases()[b];
//   //     std::cout << "  elem[" << idx << "] input=" << input[idx]
//   //               << " elem=" << elem << " recon=" << recon << "\n";
//   //   }
//   // }
// }

// TEST(Quantization, MaxAbsQuantization)
// {
//   constexpr int Length = 6;
//   constexpr int BlockSize = 2;
//   constexpr int n_blocks = Length / BlockSize;

//   float input[Length] = { 1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f };
//   float scales[n_blocks] = { 0.0f };
//   bfp::Float8_E4M3 out[Length] = {};

//   MaxAbsQuant::quantize_f32_scale<BlockSize>(input, out, scales, Length);

//   for (int b = 0; b < n_blocks; ++b) {
//     int start = b * BlockSize;
//     for (int j = 0; j < BlockSize; ++j) {
//       int idx = start + j;
//       float q = static_cast<float>(out[idx]);
//       float recon = scales[b] * q;
//       // TODO: how to test?
//       ASSERT_NEAR(input[idx], recon, 1.0) << "Mismatch at index " << idx;
//     }
//   }
// }

// TEST(Quantization, BlockVectorReconstruction)
// {
//   constexpr int Length = 6;
//   constexpr int BlockSize = 2;

//   bfp::Vector input { 1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f };
//   bfp::BlockVector<BlockSize, bfp::Float8_E4M3, float, float> res(input);

//   int num_blocks = Length / BlockSize;

//   for (int b = 0; b < num_blocks; ++b) {
//     int start = b * BlockSize;
//     for (int j = 0; j < BlockSize; ++j) {
//       int idx = start + j;
//       if (idx >= Length) { // Add bounds checking to prevent out-of-bounds access
//         FAIL() << "Index out of bounds: " << idx;
//       }
//       float elem = static_cast<float>(res.elements()[idx]);
//       float recon = res.scales()[b] * elem + res.biases()[b];
//       ASSERT_NEAR(input[idx], recon, 1e-3) << "Mismatch at index " << idx;
//     }
//   }
// }


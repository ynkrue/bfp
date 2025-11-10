#include "bfp/Types.h"

#include "bfp/quantization/Quantizer.h"
#include "bfp/tensor/BasicVector.h"
#include "bfp/tensor/BlockVector.h"

#include <iostream>

namespace quant = bfp::quantization;
using MaxAbsQuant = quant::Quantizer<quant::QuantPolicy::MaxAbs>;
using L2Quant = quant::Quantizer<quant::QuantPolicy::L2Norm>;


TEST(Quantization, test)
{
  constexpr int Length = 3 * 4;
  constexpr int BlockSize = 3;
  constexpr int n_blocks = Length / BlockSize;

  float input[Length] = {
    1.0f, 2.0f, 3.0f,
    6.0f, 6.0f, 8.0f,
    3.0f, 110.0f, 50.0f,
    6.0f, 6234.0f, 2000.0f,
  };

  float scales[n_blocks] = { 0.0f };
  bfp::Float8_E4M3 out[Length] = {};

  MaxAbsQuant::quantize_f32_scale<Length, BlockSize>(input, out, scales);

  // for (int b = 0; b < n_blocks; ++b) {
  //   int start = b * BlockSize;
  //   std::cout << "block " << b << ": scale=" << scales[b] << "\n";
  //   for (int j = 0; j < BlockSize; ++j) {
  //     int idx = start + j;
  //     float q = static_cast<float>(out[idx]);
  //     float recon = scales[b] * q;
  //     std::cout << "  elem[" << idx << "] input=" << input[idx]
  //               << " q=" << q << " recon=" << recon << "\n";
  //   }
  // }
}


TEST(Quantization, test2)
{
  constexpr int Length = 3 * 4;
  constexpr int BlockSize = 3;
  constexpr int n_blocks = Length / BlockSize;

  bfp::Vector<Length> input {
    1.0f, 2.0f, 3.0f,
    6.0f, 6.0f, 8.0f,
    3.0f, 110.0f, 50.0f,
    6.0f, 6.0f, 6.0f,
  };

  bfp::BlockVector<Length, BlockSize, bfp::Float8_E4M3, float, float> res(input);

  // for (int b = 0; b < n_blocks; ++b) {
  //   int start = b * BlockSize;
  //   std::cout << "block " << b << ": scale=" << res.scales()[b] << ", bias=" << res.biases()[b] << "\n";
  //   for (int j = 0; j < BlockSize; ++j) {
  //     int idx = start + j;
  //     float elem = static_cast<float>(res.elements()[idx]);
  //     float recon = res.scales()[b] * elem + res.biases()[b];
  //     std::cout << "  elem[" << idx << "] input=" << input[idx]
  //               << " elem=" << elem << " recon=" << recon << "\n";
  //   }
  // }
}


#include "bfp/Types.h"

#include "bfp/quantization/Quantizer.h"
#include "bfp/tensor/BasicVector.h"
#include "bfp/tensor/BlockVector.h"

#include <iostream>
#include <fstream>
#include <random>

namespace quant = bfp::quantization;
using quant::QuantPolicy;
using MaxAbsQuant = quant::Quantizer<quant::QuantPolicy::MaxAbs>;
using Pow2MaxAbsQuant = quant::Quantizer<quant::QuantPolicy::Pow2MaxAbs>;
using L2Quant = quant::Quantizer<quant::QuantPolicy::L2Norm>;

std::mt19937 gen(42);


/*
TEST(Quantization, test)
{
  constexpr int Length = 3 * 4;
  constexpr int BlockSize = 3;
  constexpr int n_blocks = Length / BlockSize;

  alignas(32) float input[Length] = {
    1.0f, 2.0f, 3.0f,
    6.0f, 6.0f, 8.0f,
    3.0f, 110.0f, 50.0f,
    1e6f, -3000.f, 34.0f,
  };

  alignas(32) float scales[n_blocks] = { 0.0f };
  alignas(32) bfp::Float8_E4M3 out[Length] = {};

  MaxAbsQuant::quantize_f32_scale<BlockSize>(input, out, scales, Length);

  for (int b = 0; b < n_blocks; ++b) {
    int start = b * BlockSize;
    std::cout << "block " << b << ": scale=" << scales[b] << "\n";
    for (int j = 0; j < BlockSize; ++j) {
      int idx = start + j;
      float q = static_cast<float>(out[idx]);
      float recon = scales[b] * q;
      std::cout << "  elem[" << idx << "] input=" << input[idx]
                << " q=" << q << " recon=" << recon << "\n";
    }
  }
}


TEST(Quantization, test2)
{
  constexpr int Length = 3 * 4;
  constexpr int BlockSize = 3;
  constexpr int n_blocks = Length / BlockSize;

  bfp::Vector input {
    1.0f, 2.0f, 3.0f,
    6.0f, 6.0f, 8.0f,
    3.0f, 110.0f, 50.0f,
    6.0f, 6.0f, 6.0f,
  };

  bfp::BlockVector<BlockSize, bfp::Float8_E4M3, float, float> res(input);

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
  */

TEST(Quantization, MaxAbsQuantization)
{
  constexpr int Length = 6;
  constexpr int BlockSize = 2;
  constexpr int n_blocks = Length / BlockSize;

  alignas(32) float input[Length] = { 1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f };
  alignas(32) float scales[n_blocks] = { 0.0f };
  alignas(32) bfp::Float8_E4M3 out[Length] = {};

  MaxAbsQuant::quantize_f32_scale<BlockSize>(input, out, scales, Length);

  for (int b = 0; b < n_blocks; ++b) {
    int start = b * BlockSize;
    for (int j = 0; j < BlockSize; ++j) {
      int idx = start + j;
      float q = static_cast<float>(out[idx]);
      float recon = scales[b] * q;
      ASSERT_NEAR(input[idx], recon, 1.0) << "Mismatch at index " << idx;
    }
    // Add assertions to verify scale values
    ASSERT_GT(scales[b], 0.0f) << "Scale should be positive for block " << b;
  }
}

TEST(Quantization, BlockVectorReconstruction)
{
  constexpr int Length = 6;
  constexpr int BlockSize = 2;

  bfp::Vector input { 1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f, -4.0f, 8.0f };
  bfp::BlockVector<BlockSize, bfp::Float8_E4M3, float, float> res(input);

  int num_blocks = Length / BlockSize;

  for (int b = 0; b < num_blocks; ++b) {
    int start = b * BlockSize;
    for (int j = 0; j < BlockSize; ++j) {
      int idx = start + j;
      if (idx >= Length) { // Add bounds checking to prevent out-of-bounds access
        FAIL() << "Index out of bounds: " << idx;
      }
      float elem = static_cast<float>(res.elements()[idx]);
      float recon = res.scales()[b] * elem + res.biases()[b];
      ASSERT_NEAR(input[idx], recon, 1e-3) << "Mismatch at index " << idx;
    }
  }
}



#if 1


// std::vector<std::pair<std::string, std::uniform_real_distribution<float>>> random_ranges() {
//     return {{"[-1, 1]", std::uniform_real_distribution<float>(-1.0f, 1.0f)},
//     {"[-10, 10]", std::uniform_real_distribution<float>(-10.0f, 10.0f)},
//     {"[-100, 100]", std::uniform_real_distribution<float>(-100.0f, 100.0f)},
//     {"[-1000, 1000]", std::uniform_real_distribution<float>(-1000.0f, 1000.0f)},
//     {"[0, 1000]", std::uniform_real_distribution<float>(0.0f, 1000.0f)},
//     {"[100, 1000]", std::uniform_real_distribution<float>(100.0f, 1000.0f)},
//     {"[500, 1000]", std::uniform_real_distribution<float>(500.0f, 1000.0f)}
//   };
// }

std::vector<std::pair<std::string, std::function<float()>>> random_ranges() {
    std::random_device rd;
    std::mt19937 gen(rd());

    auto make_uniform = [&](float a, float b) {
        return [=]() mutable {
            std::uniform_real_distribution<float> d(a, b);
            return d(gen);
        };
    };

    auto make_normal = [&](float mean, float stddev) {
        return [=]() mutable {
            std::normal_distribution<float> d(mean, stddev);
            return d(gen);
        };
    };

    auto make_loguniform = [&](float lo, float hi) {
        return [=]() mutable {
            std::uniform_real_distribution<float> d(std::log(lo), std::log(hi));
            return std::exp(d(gen));
        };
    };

    return {
        {"uniform[-1,1]", make_uniform(-1.f, 1.f)},
        {"uniform[500,1000]", make_uniform(500.0f, 1000.f)},
        {"normal(0,100)", make_normal(0.f, 100.f)},
        {"normal(500,10)", make_normal(500.0f, 10.f)},
        {"loguniform[1e-6,1e6]", make_loguniform(1e-6f, 1e6f)},
    };
}


void write_metadata(std::ofstream& file, const std::string& range_desc, const std::string& quant_type, const std::string& method) {
  file << "# Range: " << range_desc << "\n";
  file << "# Quantization Type: " << quant_type << "\n";
  file << "# Method: " << method << "\n";
  file << "# Index,Error\n";
}

template <QuantPolicy Quant, int BlockSize>
void quantize_different_ranges(const char *quant_name) {
  constexpr int length = 2 << 14;
  constexpr int n_blocks = length / BlockSize;

  auto ranges = random_ranges();

  for (auto& [range_desc, dist] : ranges) {

    //auto range_desc = std::string("[") + std::to_string((int)dist.min()) + ", " + std::to_string((int)dist.max()) + "]";
    alignas(32) float input[length];
    alignas(32) float scales[n_blocks] = { 0.0f };
    alignas(32) float biases[n_blocks] = { 0.0f };
    alignas(32) bfp::Float8_E4M3 out[length] = {};

    for (int i = 0; i < length; ++i) {
      input[i] = dist();
    }

    // Scale-only quantization
    std::string so_name = std::string(quant_name) + "_ScaleError_" + range_desc + ".txt";
    std::ofstream scaleOnlyFile(so_name);
    write_metadata(scaleOnlyFile, range_desc, quant_name, "Scale Only");
    quant::Quantizer<Quant>::template quantize_f32_scale<BlockSize>(input, out, scales, length);
    for (int b = 0; b < n_blocks; ++b) {
      int start = b * BlockSize;
      for (int j = 0; j < BlockSize; ++j) {
        int idx = start + j;
        float q = static_cast<float>(out[idx]);
        float recon = scales[b] * q;
        float error = input[idx] - recon;
        scaleOnlyFile << idx << "," << error << "\n";
      }
    }
    scaleOnlyFile.close();

    // Scale + bias quantization
    std::string sb_name = std::string(quant_name) + "_ScaleBiasError_" + range_desc + ".txt";
    std::ofstream scaleBiasFile(sb_name);
    write_metadata(scaleBiasFile, range_desc, quant_name, "Scale + Bias");
    quant::Quantizer<Quant>::template quantize_f32_scale_bias<BlockSize>(input, out, scales, biases, length);
    for (int b = 0; b < n_blocks; ++b) {
      int start = b * BlockSize;
      for (int j = 0; j < BlockSize; ++j) {
        int idx = start + j;
        float q = static_cast<float>(out[idx]);
        float recon = scales[b] * q + biases[b];
        float error = input[idx] - recon;
        scaleBiasFile << idx << "," << error << "\n";
      }
    }
    scaleBiasFile.close();
  }
}

TEST(Quantization, MaxAbsQuantizationDifferentRanges)
{
  quantize_different_ranges<QuantPolicy::MaxAbs, 32>("MaxAbs");
}

TEST(Quantization, L2NormQuantizationDifferentRanges)
{
  quantize_different_ranges<QuantPolicy::L2Norm, 32>("L2Norm");
}

TEST(Quantization, Pow2MaxAbsQuantizationDifferentRanges)
{
  quantize_different_ranges<QuantPolicy::Pow2MaxAbs, 32>("Pow2MaxAbs");
}

TEST(Quantization, MaxAbsQuantizationDetails)
{
  constexpr int length = 1024;
  constexpr int BlockSize = 16;
  constexpr int n_blocks = length / BlockSize;

  alignas(32) float input[length];
  alignas(32) float scales[n_blocks] = { 0.0f };
  alignas(32) bfp::Float8_E4M3 out[length] = {};

  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (int i = 0; i < length; ++i) {
    input[i] = dist(gen);
  }

  MaxAbsQuant::quantize_f32_scale<BlockSize>(input, out, scales, length);

  std::ofstream file("MaxAbsQuantizationDetails.txt");
  if (!file.is_open()) {
    FAIL() << "Failed to open file for writing.";
  }

  file << "# Index, Input, Element, Scale, Reconstructed\n";
  for (int b = 0; b < n_blocks; ++b) {
    int start = b * BlockSize;
    for (int j = 0; j < BlockSize; ++j) {
      int idx = start + j;
      float q = static_cast<float>(out[idx]);
      float recon = scales[b] * q;
      file << std::setw(5) << idx
           << std::setw(12) << input[idx]
           << std::setw(5) << q
           << std::setw(12) << scales[b]
           << std::setw(16) << recon << "\n";
    }
  }

  file.close();
}

TEST(Quantization, L2NormQuantizationDetails)
{
  constexpr int length = 1024;
  constexpr int BlockSize = 16;
  constexpr int n_blocks = length / BlockSize;

  alignas(32) float input[length];
  alignas(32) float scales[n_blocks] = { 0.0f };
  alignas(32) bfp::Float8_E4M3 out[length] = {};

  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (int i = 0; i < length; ++i) {
    input[i] = dist(gen);
  }

  L2Quant::quantize_f32_scale<BlockSize>(input, out, scales, length);

  std::ofstream file("L2NormQuantizationDetails.txt");
  if (!file.is_open()) {
    FAIL() << "Failed to open file for writing.";
  }

  file << "# Index, Input, Element, Scale, Reconstructed\n";
  for (int b = 0; b < n_blocks; ++b) {
    int start = b * BlockSize;
    for (int j = 0; j < BlockSize; ++j) {
      int idx = start + j;
      float q = static_cast<float>(out[idx]);
      float recon = scales[b] * q;
      file << std::setw(5) << idx
           << std::setw(12) << input[idx]
           << std::setw(5) << q
           << std::setw(12) << scales[b]
           << std::setw(16) << recon << "\n";
    }
  }

  file.close();
}

#endif

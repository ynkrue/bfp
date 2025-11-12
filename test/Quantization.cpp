#include "bfp/Types.h"

#include "bfp/quantization/Quantizer.h"
#include "bfp/tensor/BasicVector.h"
#include "bfp/tensor/BlockVector.h"

#include <iostream>
#include <fstream>
#include <random>

namespace quant = bfp::quantization;
using MaxAbsQuant = quant::Quantizer<quant::QuantPolicy::MaxAbs>;
using L2Quant = quant::Quantizer<quant::QuantPolicy::L2Norm>;

std::mt19937 gen(42);

TEST(Quantization, test)
{
  constexpr int Length = 3 * 4;
  constexpr int BlockSize = 3;
  constexpr int n_blocks = Length / BlockSize;

  alignas(32) float input[Length] = {
    1.0f, 2.0f, 3.0f,
    6.0f, 6.0f, 8.0f,
    3.0f, 110.0f, 50.0f,
    6.0f, 6234.0f, 2000.0f,
  };

  alignas(32) float scales[n_blocks] = { 0.0f };
  alignas(32) bfp::Float8_E4M3 out[Length] = {};

  MaxAbsQuant::quantize_f32_scale<BlockSize>(input, out, scales, Length);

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



#if 0

void write_metadata(std::ofstream& file, const std::string& range_desc, const std::string& quant_type, const std::string& method) {
  file << "# Range: " << range_desc << "\n";
  file << "# Quantization Type: " << quant_type << "\n";
  file << "# Method: " << method << "\n";
  file << "# Index,Error\n";
}

TEST(Quantization, MaxAbsQuantizationDifferentRanges)
{
  constexpr int length = 1024;
  constexpr int BlockSize = 16;
  constexpr int n_blocks = length / BlockSize;

  std::vector<std::pair<std::string, std::uniform_real_distribution<float>>> ranges = {
    {"[-1, 1]", std::uniform_real_distribution<float>(-1.0f, 1.0f)},
    {"[-10, 10]", std::uniform_real_distribution<float>(-10.0f, 10.0f)},
    {"[-100, 100]", std::uniform_real_distribution<float>(-100.0f, 100.0f)},
    {"[-1000, 1000]", std::uniform_real_distribution<float>(-1000.0f, 1000.0f)}
  };

  for (auto& [range_desc, dist] : ranges) {
    alignas(32) float input[length];
    alignas(32) float scales[n_blocks] = { 0.0f };
    alignas(32) bfp::Float8_E4M3 out[length] = {};

    for (int i = 0; i < length; ++i) {
      input[i] = dist(gen);
    }

    // Scale-only quantization
    std::ofstream scaleOnlyFile("MaxAbs_ScaleOnlyError_" + range_desc + ".txt");
    write_metadata(scaleOnlyFile, range_desc, "MaxAbs", "Scale Only");
    MaxAbsQuant::quantize_f32_scale<BlockSize>(input, out, scales, length);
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
    bfp::Vector inputVec(length, input);
    bfp::BlockVector<BlockSize, bfp::Float8_E4M3, float, float> res(inputVec);
    std::ofstream scaleBiasFile("MaxAbs_ScaleBiasError_" + range_desc + ".txt");
    write_metadata(scaleBiasFile, range_desc, "MaxAbs", "Scale + Bias");
    for (int b = 0; b < n_blocks; ++b) {
      int start = b * BlockSize;
      for (int j = 0; j < BlockSize; ++j) {
        int idx = start + j;
        float elem = static_cast<float>(res.elements()[idx]);
        float recon = res.scales()[b] * elem + res.biases()[b];
        float error = input[idx] - recon;
        scaleBiasFile << idx << "," << error << "\n";
      }
    }
    scaleBiasFile.close();
  }
}

TEST(Quantization, L2NormQuantizationDifferentRanges)
{
  constexpr int length = 1024;
  constexpr int BlockSize = 16;
  constexpr int n_blocks = length / BlockSize;

  std::vector<std::pair<std::string, std::uniform_real_distribution<float>>> ranges = {
    {"[-1, 1]", std::uniform_real_distribution<float>(-1.0f, 1.0f)},
    {"[-10, 10]", std::uniform_real_distribution<float>(-10.0f, 10.0f)},
    {"[-100, 100]", std::uniform_real_distribution<float>(-100.0f, 100.0f)},
    {"[-1000, 1000]", std::uniform_real_distribution<float>(-1000.0f, 1000.0f)}
  };

  for (auto& [range_desc, dist] : ranges) {
    alignas(32) float input[length];
    alignas(32) float scales[n_blocks] = { 0.0f };
    alignas(32) bfp::Float8_E4M3 out[length] = {};

    for (int i = 0; i < length; ++i) {
      input[i] = dist(gen);
    }

    // Scale-only quantization
    std::ofstream scaleOnlyFile("L2Norm_ScaleOnlyError_" + range_desc + ".txt");
    write_metadata(scaleOnlyFile, range_desc, "L2Norm", "Scale Only");

    L2Quant::quantize_f32_scale<BlockSize>(input, out, scales, length);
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
    bfp::Vector inputVec(length, input);
    bfp::BlockVector<BlockSize, bfp::Float8_E4M3, float, float> res(inputVec);
    std::ofstream scaleBiasFile("L2Norm_ScaleBiasError_" + range_desc + ".txt");
    write_metadata(scaleBiasFile, range_desc, "L2Norm", "Scale + Bias");
    for (int b = 0; b < n_blocks; ++b) {
      int start = b * BlockSize;
      for (int j = 0; j < BlockSize; ++j) {
        int idx = start + j;
        float elem = static_cast<float>(res.elements()[idx]);
        float recon = res.scales()[b] * elem + res.biases()[b];
        float error = input[idx] - recon;
        scaleBiasFile << idx << "," << error << "\n";
      }
    }
    scaleBiasFile.close();
  }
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

  std::ofstream file("MaxAbsQuantizationDetailsAVX2.txt");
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

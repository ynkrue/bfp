#include "bfp/quantization/Quantizer.h"

#include <iostream>
#include <fstream>
#include <random>
#include <cmath>
#include <functional>

namespace quant = bfp::quantization;
using quant::QuantPolicy;


// #define BFP_TEST_QUANT_ERROR 1

#if BFP_TEST_QUANT_ERROR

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
    {"loguniform[1e-6,1e6]", make_loguniform(1e-6f, 1e6f)},
    {"normal(500,10)", make_normal(500.0f, 10.f)},
    {"uniform[-1,1]", make_uniform(-1.f, 1.f)},
    // {"uniform[500,1000]", make_uniform(500.0f, 1000.f)},
    // {"normal(0,100)", make_normal(0.f, 100.f)},
  };
}

void write_metadata(std::ofstream& file, const std::string& range_desc, 
                    const std::string& quant_type, const std::string& method) {
  file << "# Range: " << range_desc << "\n";
  file << "# Quantization Type: " << quant_type << "\n";
  file << "# Method: " << method << "\n";
}

template <QuantPolicy Quant, int BlockSize>
void quantize_different_ranges(const char *quant_name) {
  constexpr int length = 2 << 14;
  constexpr int n_blocks = length / BlockSize;

  auto ranges = random_ranges();

  for (auto& [range_desc, dist] : ranges) {
    alignas(32) float input[length];
    alignas(32) float scales[n_blocks] = { 0.0f };
    alignas(32) float biases[n_blocks] = { 0.0f };
    alignas(32) bfp::Float8_E4M3 out[length] = {};

    for (int i = 0; i < length; ++i) {
      input[i] = dist();
    }

    // Scale-only quantization
    std::string so_name = std::string(quant_name) + "_ScaleOnly_" + range_desc + ".txt";
    std::ofstream scaleOnlyFile(so_name);
    write_metadata(scaleOnlyFile, range_desc, quant_name, "Scale Only");
    scaleOnlyFile << "# Block,RelL2\n";
    
    quant::Quantizer<Quant>::template quantize_f32_scale<BlockSize>(input, out, scales, length);
    for (int b = 0; b < n_blocks; ++b) {
      int start = b * BlockSize;
      double sum_sq_err = 0.0;
      double sum_sq_orig = 0.0;
      for (int j = 0; j < BlockSize; ++j) {
        int idx = start + j;
        float q = static_cast<float>(out[idx]);
        float recon = scales[b] * q;
        float err = input[idx] - recon;
        sum_sq_err += static_cast<double>(err) * static_cast<double>(err);
        sum_sq_orig += static_cast<double>(input[idx]) * static_cast<double>(input[idx]);
      }
      double rel = 0.0;
      if (sum_sq_orig > 0.0) rel = std::sqrt(sum_sq_err) / std::sqrt(sum_sq_orig);
      scaleOnlyFile << b << "," << rel << "\n";
    }
    scaleOnlyFile.close();

    // Scale + bias quantization
    std::string sb_name = std::string(quant_name) + "_ScaleBias_" + range_desc + ".txt";
    std::ofstream scaleBiasFile(sb_name);
    write_metadata(scaleBiasFile, range_desc, quant_name, "Scale+Bias");
    scaleBiasFile << "# Block,RelL2\n";
    
    quant::Quantizer<Quant>::template quantize_f32_scale_bias<BlockSize>(input, out, scales, biases, length);
    for (int b = 0; b < n_blocks; ++b) {
      int start = b * BlockSize;
      double sum_sq_err = 0.0;
      double sum_sq_orig = 0.0;
      for (int j = 0; j < BlockSize; ++j) {
        int idx = start + j;
        float q = static_cast<float>(out[idx]);
        float recon = scales[b] * q + biases[b];
        float err = input[idx] - recon;
        sum_sq_err += static_cast<double>(err) * static_cast<double>(err);
        sum_sq_orig += static_cast<double>(input[idx]) * static_cast<double>(input[idx]);
      }
      double rel = 0.0;
      if (sum_sq_orig > 0.0) rel = std::sqrt(sum_sq_err) / std::sqrt(sum_sq_orig);
      scaleBiasFile << b << "," << rel << "\n";
    }
    scaleBiasFile.close();
  }
}

TEST(Quantization, MaxAbsQuantization) {
  quantize_different_ranges<QuantPolicy::MaxAbs, 32>("MaxAbs");
}

TEST(Quantization, L2NormQuantization) {
  quantize_different_ranges<QuantPolicy::L2Norm, 32>("L2Norm");
}

TEST(Quantization, Pow2MaxAbsQuantization) {
  quantize_different_ranges<QuantPolicy::Pow2MaxAbs, 32>("Pow2MaxAbs");
}

TEST(Quantization, ScaledMaxAbsQuantization) {
  quantize_different_ranges<QuantPolicy::ScaledMaxAbs, 32>("ScaledMaxAbs");
}

template <QuantPolicy Quant, int BlockSize>
void quantize_dot_different_ranges(const char *quant_name) {
  constexpr int length = 2 << 14;
  constexpr int n_blocks = length / BlockSize;

  auto ranges = random_ranges();

  for (auto& [range_desc, dist] : ranges) {
    alignas(32) float x[length];
    alignas(32) float y[length];
    alignas(32) float scales_x[n_blocks] = { 0.0f };
    alignas(32) float biases_x[n_blocks] = { 0.0f };
    alignas(32) float scales_y[n_blocks] = { 0.0f };
    alignas(32) float biases_y[n_blocks] = { 0.0f };
    alignas(32) bfp::Float8_E4M3 out_x[length] = {};
    alignas(32) bfp::Float8_E4M3 out_y[length] = {};

    for (int i = 0; i < length; ++i) {
      x[i] = dist();
      y[i] = dist();
    }

    // Scale-only quantization
    std::string so_name = std::string(quant_name) + "_DotError_ScaleOnly_" + range_desc + ".txt";
    std::ofstream scaleOnlyFile(so_name);
    write_metadata(scaleOnlyFile, range_desc, quant_name, "Scale Only Dot Error");
    scaleOnlyFile << "# Block,RelError\n";
    
    quant::Quantizer<Quant>::template quantize_f32_scale<BlockSize>(x, out_x, scales_x, length);
    quant::Quantizer<Quant>::template quantize_f32_scale<BlockSize>(y, out_y, scales_y, length);

    for (int b = 0; b < n_blocks; ++b) {
      int start = b * BlockSize;
      double dot_orig = 0.0;
      double dot_recon = 0.0;
      for (int j = 0; j < BlockSize; ++j) {
        int idx = start + j;
        dot_orig += static_cast<double>(x[idx]) * static_cast<double>(y[idx]);
        float rx = scales_x[b] * static_cast<float>(out_x[idx]);
        float ry = scales_y[b] * static_cast<float>(out_y[idx]);
        dot_recon += static_cast<double>(rx) * static_cast<double>(ry);
      }
      double error = dot_orig - dot_recon;
      double rel = 0.0;
      double abs_orig = std::abs(dot_orig);
      if (abs_orig > 1e-10) {
        rel = std::abs(error) / abs_orig;
      }
      scaleOnlyFile << b << "," << rel << "\n";
    }
    scaleOnlyFile.close();

    // Scale + bias quantization
    std::string sb_name = std::string(quant_name) + "_DotError_ScaleBias_" + range_desc + ".txt";
    std::ofstream scaleBiasFile(sb_name);
    write_metadata(scaleBiasFile, range_desc, quant_name, "Scale+Bias Dot Error");
    scaleBiasFile << "# Block,RelError\n";
    
    quant::Quantizer<Quant>::template quantize_f32_scale_bias<BlockSize>(x, out_x, scales_x, biases_x, length);
    quant::Quantizer<Quant>::template quantize_f32_scale_bias<BlockSize>(y, out_y, scales_y, biases_y, length);

    for (int b = 0; b < n_blocks; ++b) {
      int start = b * BlockSize;
      double dot_orig = 0.0;
      double dot_recon = 0.0;
      for (int j = 0; j < BlockSize; ++j) {
        int idx = start + j;
        dot_orig += static_cast<double>(x[idx]) * static_cast<double>(y[idx]);
        float rx = scales_x[b] * static_cast<float>(out_x[idx]) + biases_x[b];
        float ry = scales_y[b] * static_cast<float>(out_y[idx]) + biases_y[b];
        dot_recon += static_cast<double>(rx) * static_cast<double>(ry);
      }
      double error = dot_orig - dot_recon;
      double rel = 0.0;
      double abs_orig = std::abs(dot_orig);
      if (abs_orig > 1e-10) {
        rel = std::abs(error) / abs_orig;
      }
      scaleBiasFile << b << "," << rel << "\n";
    }
    scaleBiasFile.close();
  }
}

TEST(Quantization, MaxAbsDotError) {
  quantize_dot_different_ranges<QuantPolicy::MaxAbs, 32>("MaxAbs");
}

TEST(Quantization, L2NormDotError) {
  quantize_dot_different_ranges<QuantPolicy::L2Norm, 32>("L2Norm");
}

TEST(Quantization, Pow2MaxAbsDotError) {
  quantize_dot_different_ranges<QuantPolicy::Pow2MaxAbs, 32>("Pow2MaxAbs");
}

TEST(Quantization, ScaledMaxAbsDotError) {
  quantize_dot_different_ranges<QuantPolicy::ScaledMaxAbs, 32>("ScaledMaxAbs");
}

template <QuantPolicy Quant, int BlockSize>
void quantize_matvec_different_ranges(const char *quant_name) {
  constexpr int n_rows = 2048;
  constexpr int n_cols = 2048;
  constexpr int n_blocks_row = n_cols / BlockSize;
  
  auto ranges = random_ranges();

  for (auto& [range_desc, dist] : ranges) {
    std::vector<float> matrix(n_rows * n_cols);
    std::vector<float> vec(n_cols);
    std::vector<float> result_orig(n_rows, 0.0f);
    std::vector<float> result_recon(n_rows, 0.0f);
    
    std::vector<float> scales_matrix(n_rows * n_blocks_row, 0.0f);
    std::vector<float> biases_matrix(n_rows * n_blocks_row, 0.0f);
    std::vector<float> scales_vec(n_blocks_row, 0.0f);
    std::vector<float> biases_vec(n_blocks_row, 0.0f);
    
    std::vector<bfp::Float8_E4M3> quant_matrix(n_rows * n_cols);
    std::vector<bfp::Float8_E4M3> quant_vec(n_cols);

    for (int i = 0; i < n_rows * n_cols; ++i) {
      matrix[i] = dist();
    }
    for (int i = 0; i < n_cols; ++i) {
      vec[i] = dist();
    }

    // Compute original result (full precision)
    for (int i = 0; i < n_rows; ++i) {
      double sum = 0.0;
      for (int j = 0; j < n_cols; ++j) {
        sum += static_cast<double>(matrix[i * n_cols + j]) * static_cast<double>(vec[j]);
      }
      result_orig[i] = static_cast<float>(sum);
    }

    // Scale-only quantization
    std::string so_name = std::string(quant_name) + "_MatVecError_ScaleOnly_" + range_desc + ".txt";
    std::ofstream scaleOnlyFile(so_name);
    write_metadata(scaleOnlyFile, range_desc, quant_name, "Scale Only MatVec Error");
    scaleOnlyFile << "# Row,RelError\n";
    
    quant::Quantizer<Quant>::template quantize_f32_scale<BlockSize>(
      vec.data(), quant_vec.data(), scales_vec.data(), n_cols);
    
    for (int i = 0; i < n_rows; ++i) {
      quant::Quantizer<Quant>::template quantize_f32_scale<BlockSize>(
        matrix.data() + i * n_cols, quant_matrix.data() + i * n_cols,
        scales_matrix.data() + i * n_blocks_row, n_cols);
      
      double sum = 0.0;
      for (int b = 0; b < n_blocks_row; ++b) {
        for (int j = 0; j < BlockSize; ++j) {
          int idx = b * BlockSize + j;
          float m_val = scales_matrix[i * n_blocks_row + b] * static_cast<float>(quant_matrix[i * n_cols + idx]);
          float v_val = scales_vec[b] * static_cast<float>(quant_vec[idx]);
          sum += static_cast<double>(m_val) * static_cast<double>(v_val);
        }
      }
      result_recon[i] = static_cast<float>(sum);
      
      double error = static_cast<double>(result_orig[i]) - static_cast<double>(result_recon[i]);
      double rel = 0.0;
      double abs_orig = std::abs(static_cast<double>(result_orig[i]));
      if (abs_orig > 1e-10) {
        rel = std::abs(error) / abs_orig;
      }
      scaleOnlyFile << i << "," << rel << "\n";
    }
    scaleOnlyFile.close();

    // Scale + bias quantization
    std::string sb_name = std::string(quant_name) + "_MatVecError_ScaleBias_" + range_desc + ".txt";
    std::ofstream scaleBiasFile(sb_name);
    write_metadata(scaleBiasFile, range_desc, quant_name, "Scale+Bias MatVec Error");
    scaleBiasFile << "# Row,RelError\n";
    
    quant::Quantizer<Quant>::template quantize_f32_scale_bias<BlockSize>(
      vec.data(), quant_vec.data(), scales_vec.data(), biases_vec.data(), n_cols);
    
    for (int i = 0; i < n_rows; ++i) {
      quant::Quantizer<Quant>::template quantize_f32_scale_bias<BlockSize>(
        matrix.data() + i * n_cols, quant_matrix.data() + i * n_cols,
        scales_matrix.data() + i * n_blocks_row, biases_matrix.data() + i * n_blocks_row, n_cols);
      
      double sum = 0.0;
      for (int b = 0; b < n_blocks_row; ++b) {
        for (int j = 0; j < BlockSize; ++j) {
          int idx = b * BlockSize + j;
          float m_val = scales_matrix[i * n_blocks_row + b] * static_cast<float>(quant_matrix[i * n_cols + idx])
                        + biases_matrix[i * n_blocks_row + b];
          float v_val = scales_vec[b] * static_cast<float>(quant_vec[idx]) + biases_vec[b];
          sum += static_cast<double>(m_val) * static_cast<double>(v_val);
        }
      }
      result_recon[i] = static_cast<float>(sum);
      
      double error = static_cast<double>(result_orig[i]) - static_cast<double>(result_recon[i]);
      double rel = 0.0;
      double abs_orig = std::abs(static_cast<double>(result_orig[i]));
      if (abs_orig > 1e-10) {
        rel = std::abs(error) / abs_orig;
      }
      scaleBiasFile << i << "," << rel << "\n";
    }
    scaleBiasFile.close();
  }
}

TEST(Quantization, MaxAbsMatVecError) {
  quantize_matvec_different_ranges<QuantPolicy::MaxAbs, 32>("MaxAbs");
}

TEST(Quantization, L2NormMatVecError) {
  quantize_matvec_different_ranges<QuantPolicy::L2Norm, 32>("L2Norm");
}

TEST(Quantization, Pow2MaxAbsMatVecError) {
  quantize_matvec_different_ranges<QuantPolicy::Pow2MaxAbs, 32>("Pow2MaxAbs");
}

TEST(Quantization, ScaledMaxAbsMatVecError) {
  quantize_matvec_different_ranges<QuantPolicy::ScaledMaxAbs, 32>("ScaledMaxAbs");
}

#endif

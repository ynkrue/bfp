// Minimal smoke test for CudaBackendProto
// This program constructs a CudaBackendProto instance to exercise
// cuBLAS Lt initialization and basic resource allocation.

#include <iostream>
#include "Backend/CudaBackendProto.h"
#include "bfp/tensor/BlockVector.h"

int main() {
	try {
		// Instantiate the prototype backend for a small vector.
		Backend::CudaBackendProto<128, 1, 128, __nv_fp8_e4m3, float, float> backend;

		std::cout << "CudaBackendProto constructed successfully." << std::endl;

		// --- Stage 2: construct two BlockVectors and do a CPU dot-product ---
		// Use the bfp::BlockVector implementation attached to the project.
		bfp::BlockVector<128, 128, uint8_t, float, float> a;
		bfp::BlockVector<128, 128, uint8_t, float, float> b;

		// Fill element data and simple scales/biases
		for (int i = 0; i < 128; ++i) {
			a.elements()[i] = static_cast<uint8_t>(i & 0xFF);
			b.elements()[i] = static_cast<uint8_t>((i * 2) & 0xFF);
		}
		// For BlockSize==128, scale and bias arrays have length 1
		a.scales()[0] = 1.0f;
		b.scales()[0] = 1.0f;
		a.biases()[0] = 0.0f;
		b.biases()[0] = 0.0f;

		float cpu_dot = a.dot(b);
		std::cout << "CPU BlockVector::dot result = " << cpu_dot << std::endl;

		return 0;
	} catch (const std::exception& e) {
		std::cerr << "Exception during CudaBackendProto construction: " << e.what() << std::endl;
		return 2;
	} catch (...) {
		std::cerr << "Unknown error during CudaBackendProto construction." << std::endl;
		return 3;
	}
}

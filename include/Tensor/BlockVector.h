#pragma once
#include "Types.h"
#include "Storage/QuantizedBlock.h"
#include "Storage/BlockLayout.h"
#include "Quantization/QuantParams.h"
#include "Storage/BlockBuffer.h"
#include "Quantization/QuantPolicy.h"
#include <vector>
#include <memory>


namespace Tensor {

    template<int Length, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    class BlockVector {

        Storage::BlockBuffer<1, BlockSize, Element_T> data;
        //AI says this is good but I'm not so sure
        Storage::BlockBuffer<1, 1, Quantization::QuantParams<Scale_T, Bias_T>> metadata;
        //smart_ptr or normal pointer?
        std::unique_ptr<Storage::BlockLayout> layout;

        size_t length;

        public:
        BlockVector() {/*...*/}
        size_t num_blocks() {/*...*/}
        Storage::QuantizedBlock<1, BlockSize, Element_T, Scale_T, Bias_T> block(size_t idx) {/*...*/}
        void requantize(const Quantization::QuantPolicy& policy) {/*...*/}
    };
}

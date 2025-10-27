#pragma once
#include "Types.h"
#include "Storage/QuantizedBlock.h"
#include "Storage/BlockLayout.h"
#include "Quantization/QuantParams.h"
#include "Storage/BlockBuffer.h"
#include <vector>
#include <memory>


namespace Tensor {

    template<int Rows, int Cols, int BlockSize, typename Element_T, typename Scale_T, typename Bias_T>
    class BlockMatrix {

        Storage::BlockBuffer<2, BlockSize, Element_T> data;
        //AI says this is good but I'm not so sure
        Storage::BlockBuffer<2, 1, Quantization::QuantParams<Scale_T, Bias_T>> metadata;
        //smart_ptr or normal pointer?
        std::unique_ptr<Storage::BlockLayout> layout;

        size_t rows;
        size_t cols;

        public:
        BlockMatrix() {/*...*/}
        size_t row_blocks() {/*...*/}
        size_t col_blocks() {/*...*/}
        Storage::QuantizedBlock<2, BlockSize, Element_T, Scale_T, Bias_T> block(size_t row, size_t col) {/*...*/}
        void requantize(const Quantization::QuantPolicy& policy) {/*...*/}
        //how does this work??
        BlockMatrix transposeView() {/*...*/}
    };
}
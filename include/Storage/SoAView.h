#pragma once
#include "Types.h"
#include "Storage/BlockLayout.h"


namespace Storage {

    template<int BlockSize, typename ElementT, typename ScaleT, typename BiasT>
    class SoAView : public BlockLayout<ElementT, ScaleT, BiasT> {
        
        //should these be smartptrs? probably not?
        ElementT* values;
        ScaleT* scales;
        BiasT* biases ;
        size_t stride;

        public:
        SoAView(ElementT* values, ScaleT* scales, BiasT* biases, size_t value_stride = BlockSize)
            : values(values), 
              scales(scales), 
              biases(biases), 
              stride(value_stride)
        {/*...*/}

        ~SoAView() override = default;

        ElementT* value_ptr(size_t block_id) override {/*...*/}
        ScaleT* scale_ptr(size_t block_id) override {/*...*/}
        BiasT* bias_ptr(size_t block_id)  override {/*...*/}
    };
}
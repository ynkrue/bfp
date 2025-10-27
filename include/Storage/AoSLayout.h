#pragma once
#include <vector>
#include <array>
#include "Types.h"


namespace Storage {
 
    //this is not explicitly specified in the SDS
    template<int BlockSize, typename ElementT, typename ScaleT, typename BiasT>
    struct BlockRecord {
        
        Quantization::QuantParams<ScaleT, BiasT> params;
        
        std::array<ElementT, BlockSize> values;
    };

    template<int BlockSize, typename ElementT, typename ScaleT, typename BiasT>
    class AoSLayout : public BlockLayout<ElementT, ScaleT, BiasT> {
        
        std::vector<BlockRecord<BlockSize, ElementT, ScaleT, BiasT>> records;

        BlockRecord& block_record(size_t i) {/*...*/}

        public:
        //Constructors ommited for clarity - if anything beyond a default constructor is needed, we can still specify it
        ~AoSLayout() override = default;

        ElementT* value_ptr(size_t block_id) override {/*...*/}
        ScaleT* scale_ptr(size_t block_id) override {/*...*/}
        BiasT* bias_ptr(size_t block_id)  override {/*...*/}
    };
}
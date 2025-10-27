#include "../types"

namespace Storage {
    
    template<int Dim, int BlockSize, typename Element_T,typename Scale_T, typename Bias_T>
    struct QuantizedBlock {
        Quantization::QuantParams<Scale_T, Bias_T> params;
        Storage::BlockLayout& layout;
        Storage::BlockBuffer<Dim, BlockSize, ElementT> values;

        public:
        //option 1
        //Wouldn't we want these two functions to not be in this class and the class to just be a struct? If yes, how do we handle the templates?
        template<typename Functor>
        void apply(Functor f) {/*...*/}
        
        std::span<Element_T> element_span(size_t block_id) {/*...*/}
    };

    //option 2
    template<typename Functor, int BlockSize, typename Element_T,typename Scale_T, typename Bias_T>
    void apply(QuantizedBlock<BlockSize, Element_T, Scale_T, Bias_T>& block, Functor f) {/*...*/}

    template<int BlockSize, typename Element_T,typename Scale_T, typename Bias_T>
    std::span<Element_T> element_span(const QuantizedBlock<BlockSize, Element_T, Scale_T, Bias_T>& block, size_t block_id) {/*...*/}
}
#include <span>

namespace Quantization {

    //option 1 - btw, what type of float?
    QuantParams from_block(const std::span<float>& block) {/*...*/}

    template<typename ScaleT, typename BiasT>
    class QuantParams{
        ScaleT scale;
        BiasT bias;
        
        public: 
        //option 2
        QuantParams(const std::span<float>& block) {/*...*/}

        //option 3
        static QuantParams from_block(const std::span<float>& block) {/*...*/}
        
        void update(const std::span<float>& block) {/*...*/}
    };
}
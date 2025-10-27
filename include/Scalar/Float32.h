#pragma once
#include "../Types.h"

namespace Scalar {

    //design doc specifies one fp8_to_fp32 function. Does that make sense?
    //If could Float32 just be replaced by float32_t (float)?
    //option 1
    Float32 e4m3_to_fp32(e4m3_t bits, float scale, float bias) {/*...*/}

    //needed?
    class Float32 {
        float value;
        //option 2
        static Float32 e4m3_to_fp32(e4m3_t bits, float scale, float bias) {/*...*/}
    }
}
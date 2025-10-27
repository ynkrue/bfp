#pragma once
#include "../Types.h"

namespace Scalar
{

    e4m3_t encode(float f) {/*...*/}

    float decode(e4m3_t f) {/*...*/}

    //ODER
    class Float8_E4M3 {
        e4m3_t internal;
        public:
        Float8_E4M3(){/*...*/}
        void encode(float f) {/*...*/}
        float decode(e4m3_t f) {/*...*/}
    }
} 

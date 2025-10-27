#pragma once
#include <vector>
#include <cstdint>

namespace Scalar {
    using e4m3_t = uint8_t;
}

namespace Storage {
    using size_t = uint64_t;

}

namespace Tensor {
    using size_t = uint64_t;
}

namespace Backend {
    //Decide on matrix type here
    using DenseMatrix_t = std::vector<std::vector<float>>;
}
    
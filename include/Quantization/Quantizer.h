#include <span>
#include "Storage/QuantizedBlock.h"
#include "Quantization/QuantPolicy.h"

namespace Quantization {

    //should this be in a class (like in SDS) and if yes, should these functinos be static?

    //Is this a span? Should we fix float to be 32bits? Should we use the custom Float32 class?
    void encode(const std::span<float>& in, Storage::QuantizedBlock& out) {/*...*/}

    void decode(const Storage::QuantizedBlock& in, std::span<float>& out) {/*...*/}

    //where is QuantPolicy?
    void requantize(Storage::QuantizedBlock& block, const QuantPolicy& policy) {/*...*/}
}

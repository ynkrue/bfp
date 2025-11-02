#include <bfp/Memory.h>

namespace bfp
{
    using bfp::scalar::Float8_E4M3;
	
    template class Memory<double>;
    template class Memory<float>;
    template class Memory<size_t>;
    template class Memory<Float8_E4M3>;

    template class Memory<const double>;
    template class Memory<const float>;
    template class Memory<const size_t>;
    template class Memory<const Float8_E4M3>;
}

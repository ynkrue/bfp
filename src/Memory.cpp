#include <bfp/Memory.h>

namespace bfp
{
    template class Memory<double>;
    template class Memory<float>;
    template class Memory<bfp::size_t>;
    template class Memory<bfp::scalar::Float8_E4M3>;

    template class Memory<const double>;
    template class Memory<const float>;
    template class Memory<const bfp::size_t>;
    template class Memory<const bfp::scalar::Float8_E4M3>;
}

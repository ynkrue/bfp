#include "bfp/vector.h"

#include <complex>
#include <cblas.h>

namespace bfp
{
    template class Vector<float>;
    template class Vector<double>;
    template class Vector<std::complex<float>>;
    template class Vector<std::complex<double>>;
}

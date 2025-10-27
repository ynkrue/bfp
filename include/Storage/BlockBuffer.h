#include <span>
#include "../Types.h"

namespace Storage {

    template<int Dim, int BlockSize, typename Element_T>
    class BlockBuffer{

        //Are Buffer_T abd DeviceBuffer_T aliases for smartPointers? Normal Pointers? For Wrapper Classes?
        //This is not yet defined anywhere, thus will not compile :)
        Buffer_T<Element_T> host_buffer;
        DeviceBuffer_T<Elenemt_T> device_buffer;
        size_t n_elements;

        public:
        BlockBuffer() {/*...*/}

        std::span<Element_T> subspan(const size_t& block_id) {/*...*/}

        DeviceBuffer_T<Element_T> device_handle() {/*...*/}

    };
}
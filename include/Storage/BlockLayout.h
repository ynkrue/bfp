#include "../Types.h"

namespace Storage {

    template <typename Element_T, typename Scale_T, typename Bias_T>
    class BlockLayout {
    public:
        virtual ~BlockLayout() = default;

        public:
        virtual Element_T* value_ptr(size_t block_id) = 0;
        virtual Scale_T* scale_ptr(size_t block_id) = 0;
        virtual Bias_T* bias_ptr(size_t block_id)  = 0;
    };
}